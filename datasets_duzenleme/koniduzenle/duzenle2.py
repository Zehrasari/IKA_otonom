import os

BASE_DIR = os.getcwd()
NEW_CLASS_ID = 0         # Tüm koni levhalar class = 0 olacak
PREFIX = "koni"          # Dosya isimleri koni_train_0001 gibi olsun

def process_split(split):
    img_dir = os.path.join(BASE_DIR, "images", split)
    lbl_dir = os.path.join(BASE_DIR, "labels", split)

    if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
        print(f"⚠️ {split} klasörü bulunamadı, atlanıyor.")
        return

    images = sorted([f for f in os.listdir(img_dir)
                     if f.lower().endswith((".jpg", ".png", ".jpeg"))])

    for i, img in enumerate(images):
        old_img = os.path.join(img_dir, img)
        old_lbl = os.path.join(lbl_dir, os.path.splitext(img)[0] + ".txt")

        # ---- label düzelt ----
        if os.path.exists(old_lbl):
            with open(old_lbl, "r", encoding="utf-8") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 0:
                    continue
                parts[0] = str(NEW_CLASS_ID)  # class id = 0
                new_lines.append(" ".join(parts))

            with open(old_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(new_lines) + "\n")

        # ---- rename ----
        new_name = f"{PREFIX}_{split}_{i:04d}"
        ext = os.path.splitext(img)[1]

        os.rename(old_img, os.path.join(img_dir, new_name + ext))
        if os.path.exists(old_lbl):
            os.rename(old_lbl, os.path.join(lbl_dir, new_name + ".txt"))

    print(f"✅ {split} klasörü işlendi ({len(images)} dosya).")

process_split("train")
process_split("val")

print("TÜM koni label'ları class=0 yapıldı ve yeniden adlandırıldı.")
