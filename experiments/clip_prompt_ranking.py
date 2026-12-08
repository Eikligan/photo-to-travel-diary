"""ARCHIV — erster CLIP-Prototyp (lag früher als ``stage2.py`` im Repo-Root).

Rankt alle Bilder eines Ordners gegen einen Text-Prompt (CLIP ViT-B/32, Cosine
Similarity + Softmax) und kopiert die Treffer oberhalb eines Schwellenwerts nach
``clip_ergebnisse/``. Ordner, Prompt und Schwellenwert sind in ``__main__`` hartkodiert.

Das ist **nicht** die Stage-2-Implementierung — die liegt in ``pipeline/stage2.py``
(Event-Clustering, MMR-Auswahl, Captioning). Diese Datei bleibt als Beleg des
explorativen Zwischenstands erhalten und wird nicht weitergepflegt.

Methodische Anmerkung: das Softmax läuft hier über die *Bilder*, nicht über mehrere
Prompts. Die ausgegebenen Prozentwerte sind damit Anteile innerhalb der Sammlung und
hängen von deren Größe ab — als absoluter Schwellenwert taugen sie nicht. Genau
deshalb arbeitet Stage 2 stattdessen mit Kosinus-Ähnlichkeit zum Event-Zentroid.
"""

import os
import shutil
import torch
import clip
from PIL import Image

def find_best_image_match(directory_path, text_prompt, threshold=10.0, verbose=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if verbose:
        print("[*] Initialisiere System...")
        print(f"[*] Verwende Hardware-Beschleunigung: {device.upper()}")
        print("[*] Lade CLIP-Modell (ViT-B/32)... Das kann einen Moment dauern.")
        
    model, preprocess = clip.load("ViT-B/32", device=device)
    
    if verbose:
        print("[*] Modell erfolgreich geladen.")

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = []
    
    if not os.path.exists(directory_path):
        print(f"[!] Fehler: Das Verzeichnis '{directory_path}' wurde nicht gefunden.")
        return

    for filename in os.listdir(directory_path):
        ext = os.path.splitext(filename)[1].lower()
        if ext in valid_extensions:
            image_paths.append(os.path.join(directory_path, filename))

    if not image_paths:
        print(f"[!] Keine Bilder im Verzeichnis '{directory_path}' gefunden.")
        return

    if verbose:
        print(f"[*] {len(image_paths)} Bilder im Verzeichnis gefunden. Starte Vorverarbeitung...")

    images = []
    valid_paths = []
    
    for idx, path in enumerate(image_paths):
        if verbose:
            print(f"    -> Lade und formatiere Bild {idx + 1}/{len(image_paths)}: {os.path.basename(path)}")
        try:
            img = Image.open(path).convert("RGB")
            images.append(preprocess(img))
            valid_paths.append(path)
        except Exception as e:
            print(f"[!] Konnte {path} nicht laden: {e}")

    if not images:
        print("[!] Kein Bild konnte erfolgreich verarbeitet werden.")
        return

    if verbose:
        print("[*] Konvertiere Bilder in PyTorch-Tensoren...")
        
    image_input = torch.stack(images).to(device)
    text_input = clip.tokenize([text_prompt]).to(device)

    if verbose:
        print(f"[*] Extrahiere Features für deinen Prompt: '{text_prompt}'...")

    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_input)
        
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        
        if verbose:
            print("[*] Berechne Ähnlichkeit (Cosine Similarity) zwischen Text und allen Bildern...")
            
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=0)

    probs = similarity[:, 0].cpu().numpy()
    
    results = [(valid_paths[i], probs[i] * 100) for i in range(len(valid_paths))]
    results.sort(key=lambda x: x[1], reverse=True)

    # --- AUSGABE DER ERGEBNISSE ---
    print("\n" + "="*60)
    print(f"🎯 ERGEBNISSE FÜR PROMPT: '{text_prompt}'")
    print("="*60)
    
    if verbose:
        print("Detaillierte Auswertung aller Bilder:\n")
        for rank, (path, score) in enumerate(results):
            filename = os.path.basename(path)
            print(f"  {rank + 1:>2}. {filename:<35} | Übereinstimmung: {score:>6.2f}%")
        print("-" * 60)

    best_path, best_score = results[0]
    print(f"\n🏆 Bester Treffer: {os.path.basename(best_path)} ({best_score:.2f}%)")
    print("="*60)

    # --- BILDER KOPIEREN BASIEREND AUF SCHWELLENWERT ---
    # Filter die Ergebnisse, die über oder gleich dem Schwellenwert sind
    filtered_results = [item for item in results if item[1] >= threshold]
    
    if filtered_results:
        # Erstelle einen Zielordner im aktuellen Verzeichnis
        output_directory = "clip_ergebnisse"
        os.makedirs(output_directory, exist_ok=True)
        
        print(f"\n[*] Kopiere Bilder mit >= {threshold:.2f}% Übereinstimmung nach:")
        print(f"    -> {output_directory}\n")
        
        for path, score in filtered_results:
            filename = os.path.basename(path)
            target_path = os.path.join(output_directory, filename)
            try:
                # Kopiert die Datei (shutil.copy erhält die Datei, shutil.move würde sie verschieben)
                shutil.copy(path, target_path)
                print(f"    [+] {filename} ({score:.2f}%) erfolgreich kopiert.")
            except Exception as e:
                print(f"    [!] Fehler beim Kopieren von {filename}: {e}")
                
        print(f"\n[✓] Fertig! {len(filtered_results)} Bilder wurden exportiert.")
    else:
        print(f"\n[!] Kein Bild hat den Schwellenwert von {threshold:.2f}% erreicht. Es wurde nichts kopiert.")


if __name__ == "__main__":
    ordner_pfad = "./filtered_stage1"
    such_prompt = "A wide angle travel photography shot of a famous landmark, scenic landscape, or beautiful city architecture."
    
    # Abfrage des Prozent-Schwellenwerts
    try:
        schwellenwert_eingabe = "0.01"
        if schwellenwert_eingabe.strip() == "":
            schwellenwert = 10.0
        else:
            schwellenwert = float(schwellenwert_eingabe)
    except ValueError:
        print("[!] Ungültige Eingabe. Verwende Standardwert von 10.0%")
        schwellenwert = 10.0
    
    find_best_image_match(ordner_pfad, such_prompt, threshold=schwellenwert, verbose=True)