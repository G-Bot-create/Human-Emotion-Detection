# Human-Emotion-Detection
Real-time human face detection using webcam , OpenCV, and Transformers-based deep learning models.
import cv2
from transformers import pipeline 
from PIL import Image

emotion_classifier =pipeline(
    "image-classification",
    model ="trpakov/vit-face-expression"
)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

camera = cv2.VideoCapture(0)
print("Press Q to Quit")

while True:
    success, frame = camera.read()
    if not success:
        print("Failed to access webcam")
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
         gray,
         scaleFactor =1.1,
         minNeighbors =5,
         minSize =(100,100)
     )
        
    for(x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        face_crop =frame[y:y+h,x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))

        predictions = emotion_classifier(face_pil)
        top_prediction =predictions[0]
        emotion = top_prediction['label']

        confidence = top_prediction['score']

        text =f"{emotion}:{confidence:.2f}"

        cv2.putText(
        frame ,
        text,
        (x,y-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,255,0),
        2
        )
    cv2.imshow("AI EMOTION DETECTOR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()
