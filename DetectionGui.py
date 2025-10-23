import tkinter as tk
import customtkinter as ck

import cv2
import numpy as np
from PIL import Image, ImageTk

from keras.models import model_from_json


window = tk.Tk()
window.geometry("640x800")  
window.title("Sign Language Recognition")
ck.set_appearance_mode("dark")


charLabel = ck.CTkLabel(window, height=40, width=150, font=("Arial", 20), text_color="black", padx=10)
charLabel.place(x=10, y=10)
charLabel.configure(text='CHAR')

wordsLabel = ck.CTkLabel(window, height=40, width=150, font=("Arial", 20), text_color="black", padx=10)
wordsLabel.place(x=180, y=10)
wordsLabel.configure(text='WORDS')

probLabel = ck.CTkLabel(window, height=40, width=150, font=("Arial", 20), text_color="black", padx=10)
probLabel.place(x=350, y=10)
probLabel.configure(text='PROB')


charBox = ck.CTkLabel(window, height=60, width=150, font=("Arial", 24), text_color="white", fg_color="blue")
charBox.place(x=10, y=60)
charBox.configure(text='-')

wordsBox = ck.CTkLabel(window, height=60, width=150, font=("Arial", 24), text_color="white", fg_color="blue")
wordsBox.place(x=180, y=60)
wordsBox.configure(text='')

probBox = ck.CTkLabel(window, height=60, width=150, font=("Arial", 24), text_color="white", fg_color="blue")
probBox.place(x=350, y=60)
probBox.configure(text='0%')



def reset_words():
    global accumulated_words
    accumulated_words = ""
    wordsBox.configure(text=accumulated_words)

resetButton = ck.CTkButton(window, text='RESET', command=reset_words, height=40, width=150, font=("Arial", 20), text_color="white", fg_color="red")
resetButton.place(x=10, y=600)



video_frame = tk.Frame(window, height=360, width=360)
video_frame.place(x=60, y=180)  
lmain = tk.Label(video_frame)
lmain.place(x=0, y=0)


try:
    json_file = open("Model/languagedetectionmodel224x224.json", "r")
    model_json = json_file.read()
    json_file.close()
    model = model_from_json(model_json)
    model.load_weights("Model/languagedetectionmodel224x224.h5")
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()


labels = ['A', 'B', 'C', 'Friend', 'Help']  


cap = cv2.VideoCapture(0)  
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()


accumulated_words = ""

def extract_features(image):
    
    edges = cv2.Canny(image, threshold1=100, threshold2=200)
    feature = np.array(edges, dtype=np.float32)
    feature = feature.reshape(1, 224, 224, 1)
    return feature / 255.0

def predict_sign():
    global accumulated_words

    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        window.after(10, predict_sign)
        return

    
    roi_x_start, roi_y_start = 0, 40
    roi_x_end, roi_y_end = 300, 300
    cv2.rectangle(frame, (roi_x_start, roi_y_start), (roi_x_end, roi_y_end), (0, 165, 255), 2)
    
    
    crop_frame = frame[roi_y_start:roi_y_end, roi_x_start:roi_x_end]
    gray = cv2.cvtColor(crop_frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (224, 224))
    processed = extract_features(resized)

    
    try:
        pred = model.predict(processed)
        prediction_label = labels[pred.argmax()]
        confidence = np.max(pred) * 100
    except Exception as e:
        print(f"Prediction error: {e}")
        prediction_label = '-'
        confidence = 0.0

    
    charBox.configure(text=prediction_label)
    probBox.configure(text=f"{confidence:.2f}%")

    
    if confidence > 70 and prediction_label not in ['Friend', 'Help']:  # Adjust thresholds and conditions as needed
        accumulated_words += prediction_label + " "
        wordsBox.configure(text=accumulated_words.strip())

    
    cv2.rectangle(frame, (roi_x_start, roi_y_start), (roi_x_end, roi_y_end), (0, 165, 255), 2)
    cv2.putText(frame, f'{prediction_label} {confidence:.2f}%', (roi_x_start, roi_y_start - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    
    cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(cv2image)
    imgtk = ImageTk.PhotoImage(image=img)
    lmain.imgtk = imgtk
    lmain.configure(image=imgtk)

    
    window.after(10, predict_sign)


predict_sign()


window.mainloop()


cap.release()
cv2.destroyAllWindows()
