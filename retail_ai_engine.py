# ======================================================
# RETAIL AI ENGINE v6.3 – EMPLOYEE FILTER EDITION
# Features: Purchase + Demographics + Employee Exclusion
# ======================================================

!pip install -q ultralytics deep-sort-realtime insightface onnxruntime-gpu

import cv2, os, numpy as np, pandas as pd, math, time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# 1. CONFIGURATION
# =========================
VIDEO_PATH = "/content/IMG_4515.MP4"
OUTPUT_VIDEO = "retail_v6_employee_filter.mp4"

# منطقة الكاشير
CHECKOUT_ZONE = [100, 200, 450, 600]

DETECTION_MODEL = "yolov8m.pt"
CONF_THRES = 0.35
PROCESS_EVERY = 2

# إعدادات الوجه
MIN_FACE_SIZE = 10
MIN_FACE_CONF = 0.30
FACE_MATCH_THRESHOLD = 0.60
FACES_NEEDED = 1

# === 🛡️ إعدادات فلتر الموظفين (الجديد) ===
# أي شخص يبقى أكثر من هذه المدة يعتبر موظفاً ويتم حذفه
EMPLOYEE_MAX_HOURS = 3
EMPLOYEE_THRESHOLD_SECONDS = EMPLOYEE_MAX_HOURS * 3600

# =========================
# 2. METRICS
# =========================
metrics = {
    "total_frames": 0, "processing_time": 0, "total_detections": 0,
    "faces_attempted": 0, "faces_accepted": 0, "faces_rejected": 0,
    "reid_matches": 0, "new_identities": 0, "face_confs": []
}

# =========================
# 3. MODELS SETUP
# =========================
cap = cv2.VideoCapture(VIDEO_PATH)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS)
if FPS == 0 or math.isnan(FPS): FPS = 25

out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

print("🚀 Loading Models...")
model = YOLO(DETECTION_MODEL)
tracker = DeepSort(max_age=120, n_init=3, max_iou_distance=0.7, max_cosine_distance=0.2, nn_budget=100)
face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0, det_size=(640,640))

# =========================
# 4. DATABASES
# =========================
customer_db = {}
customers = {} # سيتم تخزين start_frame و end_frame هنا
track_faces = {}
track_to_customer = {}
NEXT_ID = 1

# =========================
# 5. FUNCTIONS
# =========================
def safe_crop(frame, box):
    l,t,r,b = box
    l,t = max(0,l), max(0,t)
    r,b = min(W-1,r), min(H-1,b)
    if r<=l or b<=t: return None
    return frame[t:b, l:r]

def extract_face(frame, box):
    metrics["faces_attempted"] += 1
    crop = safe_crop(frame, box)
    if crop is None or crop.shape[0] < MIN_FACE_SIZE or crop.shape[1] < MIN_FACE_SIZE:
        metrics["faces_rejected"] += 1
        return None

    try: faces = face_app.get(crop)
    except: return None

    if not faces:
        metrics["faces_rejected"] += 1
        return None

    f = sorted(faces, key=lambda x: x.det_score, reverse=True)[0]
    if f.det_score < MIN_FACE_CONF:
        metrics["faces_rejected"] += 1
        return None

    metrics["faces_accepted"] += 1
    metrics["face_confs"].append(f.det_score)
    return f

def identify_customer(emb, current_frame):
    global NEXT_ID
    # دالة مساعدة لتهيئة بيانات العميل الجديد
    def create_new_customer(id, embedding):
        customer_db[id] = [embedding]
        customers[id] = {
            "visits": 1, "purchased": False,
            "start_frame": current_frame, # تسجيل وقت الدخول
            "end_frame": current_frame    # تسجيل وقت الخروج (مبدئياً هو نفسه)
        }

    if len(customer_db) == 0:
        create_new_customer(NEXT_ID, emb)
        metrics["new_identities"] += 1
        cid = NEXT_ID; NEXT_ID += 1
        return cid, True

    sims = []
    known_ids = list(customer_db.keys())
    for cid in known_ids:
        base = np.mean(np.vstack(customer_db[cid]), axis=0)
        sim = cosine_similarity(emb.reshape(1,-1), base.reshape(1,-1))[0][0]
        sims.append(sim)

    best_sim = max(sims)
    best_cid = known_ids[np.argmax(sims)]

    if best_sim > FACE_MATCH_THRESHOLD:
        customer_db[best_cid].append(emb)
        customers[best_cid]["visits"] += 1
        # تحديث وقت آخر ظهور للعميل القديم
        customers[best_cid]["end_frame"] = current_frame
        metrics["reid_matches"] += 1
        return best_cid, False
    else:
        create_new_customer(NEXT_ID, emb)
        metrics["new_identities"] += 1
        cid = NEXT_ID; NEXT_ID += 1
        return cid, True

def check_checkout_zone(cx, cy):
    x1, y1, x2, y2 = CHECKOUT_ZONE
    return x1 < cx < x2 and y1 < cy < y2

# =========================
# 6. MAIN LOOP
# =========================
print("🎥 Starting Analysis with Employee Filter...")
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret: break
    metrics["total_frames"] += 1

    cv2.rectangle(frame, (CHECKOUT_ZONE[0], CHECKOUT_ZONE[1]), (CHECKOUT_ZONE[2], CHECKOUT_ZONE[3]), (0,0,255), 2)

    if metrics["total_frames"] % PROCESS_EVERY == 0:
        results = model(frame, conf=CONF_THRES, verbose=False)[0]
        detections = []
        for b in results.boxes:
            if int(b.cls[0]) == 0:
                x1,y1,x2,y2 = map(int, b.xyxy[0])
                detections.append(([x1,y1,x2-x1,y2-y1], float(b.conf[0]), "person"))

        metrics["total_detections"] += len(detections)
        tracks = tracker.update_tracks(detections, frame=frame)

        for tr in tracks:
            if not tr.is_confirmed(): continue
            tid = tr.track_id
            l,t,r,b = map(int, tr.to_ltrb())
            cx, cy = (l+r)//2, (t+b)//2

            if tid not in track_faces: track_faces[tid] = []

            if tid not in track_to_customer or len(track_faces[tid]) < 3:
                face = extract_face(frame, (l,t,r,b))
                if face:
                    track_faces[tid].append(face.embedding)
                    tr.age = int(face.age)
                    tr.gender = "M" if face.gender==1 else "F"

            if tid not in track_to_customer and len(track_faces[tid]) >= FACES_NEEDED:
                emb = np.mean(np.vstack(track_faces[tid]), axis=0)
                # نمرر رقم الفريم الحالي لتسجيل الوقت
                cid, is_new = identify_customer(emb, metrics["total_frames"])
                track_to_customer[tid] = cid
                if hasattr(tr, 'age'):
                    customers[cid].update({"age": tr.age, "gender": tr.gender})

            if tid in track_to_customer:
                cid = track_to_customer[tid]
                # تحديث مستمر لوقت الخروج طالما الشخص موجود في الكاميرا
                customers[cid]["end_frame"] = metrics["total_frames"]

                if check_checkout_zone(cx, cy):
                    customers[cid]["purchased"] = True

                c = customers[cid]
                color = (0,255,0) if c.get("purchased") else (0,255,255)
                buy_txt = "[$$$]" if c.get("purchased") else ""

                label1 = f"ID:{cid} Vis:{c.get('visits')}"
                label2 = f"{c.get('gender','?')} {c.get('age','?')} {buy_txt}"

                cv2.rectangle(frame, (l,t), (r,b), color, 2)
                cv2.putText(frame, label1, (l,t-20), 0, 0.6, color, 2)
                cv2.putText(frame, label2, (l,t-5), 0, 0.6, color, 2)

    out.write(frame)

end_time = time.time()
metrics["processing_time"] = end_time - start_time
cap.release()
out.release()

# =========================
# 7. GENERATE REPORTS (WITH FILTERING)
# =========================
print("
🧹 Filtering Employees (> 3 hours)...")

final_customer_data = []
employees_removed = 0

for cid, data in customers.items():
    # حساب المدة بالثواني
    duration_frames = data["end_frame"] - data["start_frame"]
    duration_seconds = duration_frames / FPS
    duration_hours = duration_seconds / 3600

    # شرط الموظف: إذا المدة أكبر من الحد المسموح
    if duration_seconds > EMPLOYEE_THRESHOLD_SECONDS:
        employees_removed += 1
        print(f"❌ ID {cid} Removed (Employee). Duration: {duration_hours:.2f} hours")
        continue # تخطي هذا الشخص ولا تضفه للتقرير

    # إضافة الزبائن الحقيقيين فقط
    final_customer_data.append({
        "customer_id": cid,
        "visits": data["visits"],
        "gender": data.get("gender"),
        "age": data.get("age"),
        "purchased": data["purchased"],
        "duration_sec": round(duration_seconds, 2) # أضفنا مدة الزيارة للفائدة
    })

# إنشاء DataFrame من القائمة المفلترة
df_customers = pd.DataFrame(final_customer_data)
if not df_customers.empty:
    df_customers.to_csv("report_business.csv", index=False)
else:
    print("⚠️ All detected persons were filtered out as employees!")

# Technical Report
total_attempts = metrics["faces_attempted"] + 1e-6
avg_conf = np.mean(metrics["face_confs"]) if metrics["face_confs"] else 0

tech_report = {
    "Total Frames": metrics["total_frames"],
    "Time (s)": round(metrics["processing_time"], 2),
    "Total Detections": metrics["total_detections"],
    "Raw IDs Detected": len(customers),
    "Employees Removed": employees_removed,
    "Final Valid Customers": len(df_customers),
    "Avg Face Confidence": round(avg_conf, 4),
    "ReID Matches": metrics["reid_matches"]
}

df_tech = pd.DataFrame([tech_report])
df_tech.to_csv("report_technical_accuracy.csv", index=False)

print("
" + "="*40)
print("📊 BUSINESS SUMMARY (Real Customers Only):")
if not df_customers.empty:
    print(df_customers.head())
print("
⚙️ ACCURACY SUMMARY:")
print(df_tech.T)
print("="*40)
print("✅ Done! Files Saved: report_business.csv, report_technical_accuracy.csv")