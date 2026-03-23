import cv2
from ultralytics import YOLO

# Wczytanie modelu YOLOv8 (wersja lekka)
model = YOLO("yolov8n.pt")   # automatycznie pobierze model przy pierwszym uruchomieniu

# Uruchomienie kamery
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Jakaś zmiana - nie można otworzyć kamery!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Predykcja YOLO
    results = model(frame, verbose=False)

    detected_wineglass = False

    # Przegląd detekcji
    for det in results[0].boxes:
        cls = int(det.cls[0])          # numer klasy
        label = model.names[cls]       # nazwa klasy

        if label.lower() == "wine glass":
            detected_wineglass = True

    # Wypisywanie wyniku
    if detected_wineglass:
        print("TAK")
    else:
        print("NIE")

    # Podgląd z kamerą + narysowane detekcje
    annotated = results[0].plot()
    cv2.imshow("Wykrywanie kieliszka wina (YOLOv8)", annotated)

    # Wyjście po naciśnięciu klawisza 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
