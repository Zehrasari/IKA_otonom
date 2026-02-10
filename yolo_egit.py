from ultralytics import YOLO

def main():

    model = YOLO('yolov8n.pt')

    # Eğitimi Başlat
    results = model.train(
        data='dataset/data.yaml',  # Hazırladığımız yaml dosyası
        epochs=40,         # Veri setinin üzerinden kaç kez geçeceği
        imgsz=640,         # Resim boyutu
        batch=16,          # Her seferde işlenecek resim sayısı
        device='cpu',        # Ekran kartın varsa '0', yoksa 'cpu' yaz
    )

    print("Eğitim tamamlandı!")

if __name__ == '__main__':
    main()