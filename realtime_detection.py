import cv2
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from ultralytics import YOLO
from pose_classifier import classify_pose

# ==========================
# CHỌN VIDEO
# ==========================
root = Tk()
root.withdraw()
video_path = askopenfilename(
    title="Chọn video",
    filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")]
)

if not video_path:
    exit()

# ==========================
# LOAD MODEL
# ==========================
model = YOLO("models/yolov8n-pose.pt")
cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    if len(results):
        result = results[0]

        if result.keypoints is not None:
            persons = result.keypoints.xy.cpu().numpy()

            for person in persons:
                status = classify_pose(person)
                valid = person[(person[:, 0] > 0) & (person[:, 1] > 0)]

                if len(valid) < 5:
                    continue

                min_x = int(valid[:, 0].min())
                min_y = int(valid[:, 1].min())
                max_x = int(valid[:, 0].max())
                max_y = int(valid[:, 1].max())

                if status == "STANDING":
                    color = (0, 255, 0)
                elif status == "BENDING":
                    color = (0, 165, 255)
                elif status == "SITTING":
                    color = (0, 255, 255)
                elif status == "FALL":
                    color = (0, 0, 255)
                else:
                    color = (255, 255, 255)

                # Vẽ Box
                cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), color, 2)

                # Vẽ chữ trạng thái
                cv2.putText(
                    frame, str(status), (min_x, min_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
                )

                # ==========================
                # VẼ CHẤM (DOTS) LÊN KHỚP
                # ==========================
                for px, py in valid:
                    # Vẽ một chấm màu đỏ ở mỗi điểm khớp (tay, chân, v.v.)
                    cv2.circle(frame, (int(px), int(py)), 4, (0, 0, 255), -1)

    cv2.imshow("Pose Detection", frame)

    if cv2.waitKey(20) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()