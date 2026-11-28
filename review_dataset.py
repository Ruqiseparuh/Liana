import json
import os

DATASET_FILE = os.path.join("dataset", "dataset_training.jsonl")

def review_dataset():
    if not os.path.exists(DATASET_FILE):
        print(f"File {DATASET_FILE} tidak ditemukan!")
        return

    # Baca semua data yang ada di dataset
    entries = []
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    total = len(entries)
    if total == 0:
        print("Tidak ada data ditemukan di dalam dataset.")
        return

    print(f"Total percakapan ditemukan: {total}")
    print("Petunjuk: [K] Keep | [D] Delete | [E] Edit | [S] Skip/Lompat | [Q] Quit & Save\n")

    processed_entries = []
    idx = 0

    while idx < total:
        entry = entries[idx]
        print("=" * 60)
        print(f"Data [{idx + 1}/{total}]")
        print(f"Waktu    : {entry.get('timestamp', '-')}")
        print(f"User     : {entry.get('user', '-')}")
        print(f"Prompt   : {entry.get('prompt', '')}")
        print(f"Response : {entry.get('response', '')}")
        print("-" * 60)

        while True:
            choice = input("Pilihan kamu (k/d/e/s/q): ").strip().lower()

            if choice in ['k', '1']:
                processed_entries.append(entry)
                print("-> Data DISIMPAN.\n")
                idx += 1
                break

            elif choice in ['d', '2']:
                print("-> Data DIHAPUS.\n")
                idx += 1
                break

            elif choice in ['e', '3']:
                print("\n--- EDIT DATA MANUAL ---")
                print("Tekan Enter langsung jika tidak mau mengubah teks tersebut.")
                
                new_prompt = input(f"Prompt asal  : {entry.get('prompt', '')}\nPrompt baru  : ").strip()
                new_response = input(f"Response asal: {entry.get('response', '')}\nResponse baru: ").strip()

                if new_prompt:
                    entry['prompt'] = new_prompt
                if new_response:
                    entry['response'] = new_response

                processed_entries.append(entry)
                print("-> Data BERHASIL DIPERBARUI.\n")
                idx += 1
                break

            # FITUR SKIP / LOMPAT DATA
            elif choice == 's' or choice.startswith('s '):
                parts = choice.split()
                target_num = None
                
                # Jika user langsung ketik 's 10'
                if len(parts) > 1 and parts[1].isdigit():
                    target_num = int(parts[1])
                else:
                    target_input = input(f"Lompat ke data nomor berapa? (1 - {total}): ").strip()
                    if target_input.isdigit():
                        target_num = int(target_input)

                if target_num and 1 <= target_num <= total:
                    if target_num - 1 < idx:
                        print("⚠️ Tidak bisa lompat mundur ke data yang sudah di-review.")
                    else:
                        # Simpan data yang dilewati agar tidak hilang
                        skipped_count = (target_num - 1) - idx
                        for i in range(idx, target_num - 1):
                            processed_entries.append(entries[i])
                        
                        print(f"-> Melewati {skipped_count} data. Langsung menuju Data [{target_num}/{total}].\n")
                        idx = target_num - 1
                        break
                else:
                    print(f"Nomor tidak valid! Harus antara 1 dan {total}.")

            elif choice in ['q', '4']:
                print("\nSesi dihentikan. Menyimpan perubahan...")
                break

            else:
                print("Pilihan tidak valid! Masukkan 'k', 'd', 'e', 's' (skip), atau 'q'.")

        if choice in ['q', '4']:
            break

    # Gabungkan data yang sudah direview dengan sisa data yang belum direview
    remaining_entries = entries[idx:]
    final_entries = processed_entries + remaining_entries

    # Timpa langsung file dataset_training.jsonl
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        for item in final_entries:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("=" * 60)
    print("PROSES SELESAI!")
    print(f"Total data tersimpan di {DATASET_FILE}: {len(final_entries)}")
    print("=" * 60)

if __name__ == "__main__":
    review_dataset()
    print(f"PROSES SELESAI!")
    print(f"Jumlah data yang disimpan ke {OUTPUT_FILE}: {len(cleaned_entries)}")
    print("=" * 60)

if __name__ == "__main__":
    review_dataset()