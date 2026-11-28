import os
import re
import time
import random
import threading
import tkinter as tk
from PIL import Image, ImageTk

SPRITES_DIR = "sprites"
CHROMA_KEY = "#010101"  # Warna kunci transparansi Windows
DEFAULT_OUTFIT = "biasa"
KNOWN_OUTFITS = {"biasa", "fantasy"}


class LianaDesktopOverlay:
    def __init__(self, target_height: int = 380):
        self.target_height = target_height
        self.current_outfit = DEFAULT_OUTFIT
        self.current_pose = "stand"       # "stand" atau "sit"
        self.current_emotion = "neutral"
        self.current_variant = ""         # "", "2", "3", dst.
        self.auto_sit_idle = True
        self.last_interaction_time = time.time()

        self.is_speaking = False
        self.talk_frame_toggle = False
        self.last_talk_tick = 0.0
        self.always_on_top = True

        self.raw_images = {}              # {filename_stem: PIL.Image RGBA}
        self.tk_cache = {}                # {(filename_stem, height): ImageTk.PhotoImage}
        self.available_emotions = []
        self.emotion_variants = {}        # {"happy": ["", "2"], ...}
        self.available_outfits = [DEFAULT_OUTFIT]
        self.lock = threading.Lock()

        # Inisialisasi Window Transparan Windows
        self.root = tk.Tk()
        self.root.title("Liana Companion")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", self.always_on_top)
        self.root.configure(bg=CHROMA_KEY)
        self.root.wm_attributes("-transparentcolor", CHROMA_KEY)

        self.outfit_var = tk.StringVar(value=self.current_outfit)

        self.canvas = tk.Canvas(
            self.root,
            bg=CHROMA_KEY,
            highlightthickness=0,
            bd=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.image_item = self.canvas.create_image(0, 10, anchor=tk.NW)

        os.makedirs(SPRITES_DIR, exist_ok=True)
        self.reload_sprites()

        # Kontrol Mouse: Drag (Klik Kiri), Toggle Duduk/Berdiri (Double-Click), Menu (Klik Kanan)
        self._drag_x = 0
        self._drag_y = 0
        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<Double-Button-1>", lambda e: self.toggle_pose())
        self.canvas.bind("<ButtonRelease-3>", self._show_context_menu)

        self._render_current_frame(offset_y=10)
        self._place_bottom_right()

    def _parse_sprite_name(self, stem: str):
        """Memecah nama file menjadi (outfit, pose, base_emotion, variant_num, is_talk)."""
        s = stem.lower()
        is_talk = False
        if s.endswith("_talk"):
            is_talk = True
            s = s[:-5]

        outfit = DEFAULT_OUTFIT
        for cand in KNOWN_OUTFITS:
            if s.startswith(f"{cand}_"):
                outfit = cand
                s = s[len(cand) + 1:]
                break

        pose = "stand"
        if s.startswith("sit_"):
            pose = "sit"
            s = s[4:]

        # Pisahkan nama emosi murni dengan nomor varian di belakang (misal happy2 -> happy, 2)
        match = re.match(r"^([a-zA-Z_-]+?)_?(\d*)$", s)
        if match:
            emotion = match.group(1) or "neutral"
            variant = match.group(2) or ""
        else:
            emotion = s if s else "neutral"
            variant = ""

        return outfit, pose, emotion, variant, is_talk

    def reload_sprites(self):
        """Memuat ulang semua file PNG dari folder sprites/."""
        new_raw = {}
        emotions = []
        variants_map = {}
        outfits = [DEFAULT_OUTFIT]

        if os.path.exists(SPRITES_DIR):
            for fname in sorted(os.listdir(SPRITES_DIR)):
                if fname.lower().endswith(".png"):
                    key = os.path.splitext(fname)[0].lower()
                    path = os.path.join(SPRITES_DIR, fname)
                    try:
                        img = Image.open(path).convert("RGBA")
                        new_raw[key] = img

                        outfit, pose, emotion, variant, _ = self._parse_sprite_name(key)
                        if outfit not in outfits:
                            outfits.append(outfit)
                        if emotion not in emotions:
                            emotions.append(emotion)
                        variants_map.setdefault(emotion, set()).add(variant)
                    except Exception as e:
                        print(f"[Sprite Error] Gagal memuat {fname}: {e}")

        if not new_raw:
            placeholder = Image.new("RGBA", (260, 320), (30, 30, 40, 230))
            new_raw["neutral"] = placeholder
            emotions = ["neutral"]
            variants_map = {"neutral": {""}}

        with self.lock:
            self.raw_images = new_raw
            self.tk_cache.clear()
            self.available_emotions = emotions if emotions else ["neutral"]
            self.emotion_variants = {k: sorted(list(v)) for k, v in variants_map.items()}
            self.available_outfits = outfits

            if self.current_emotion not in self.available_emotions:
                self.current_emotion = self.available_emotions[0]
            valid_vars = self.emotion_variants.get(self.current_emotion, [""])
            if self.current_variant not in valid_vars:
                self.current_variant = valid_vars[0]
            if self.current_outfit not in self.available_outfits:
                self.current_outfit = DEFAULT_OUTFIT

        self.outfit_var.set(self.current_outfit)
        self._build_context_menu()
        print(
            f"[Desktop Pet] Pakaian: {', '.join(self.available_outfits)} | "
            f"Emosi ({len(self.available_emotions)}): {', '.join(self.available_emotions)}"
        )

    def get_available_emotions(self) -> list:
        with self.lock:
            return list(self.available_emotions)

    def get_available_outfits(self) -> list:
        with self.lock:
            return list(self.available_outfits)

    def set_outfit(self, outfit: str):
        """Mengubah pakaian aktif (misal: 'biasa' atau 'fantasy')."""
        if not outfit:
            return
        clean = outfit.strip().lower()
        self.last_interaction_time = time.time()
        with self.lock:
            if clean in self.available_outfits or clean in KNOWN_OUTFITS:
                self.current_outfit = clean
        self.outfit_var.set(self.current_outfit)
        print(f"[Desktop Pet] Pakaian diubah ke: {self.current_outfit}")

    def set_emotion(self, emotion: str):
        """Mengubah emosi aktif & mengacak varian bernomor (happy / happy2) secara otomatis."""
        if not emotion:
            return
        _, _, clean_emo, explicit_var, _ = self._parse_sprite_name(emotion.strip().lower())
        self.last_interaction_time = time.time()

        with self.lock:
            target_emo = None
            if clean_emo in self.available_emotions:
                target_emo = clean_emo
            else:
                target_emo = next((e for e in self.available_emotions if clean_emo in e or e in clean_emo), None)

            if target_emo:
                self.current_emotion = target_emo
                variants = self.emotion_variants.get(target_emo, [""])
                if explicit_var and explicit_var in variants:
                    self.current_variant = explicit_var
                else:
                    self.current_variant = random.choice(variants)

    def set_pose(self, pose: str):
        """Mengubah pose antara 'stand' dan 'sit'."""
        p = pose.strip().lower()
        if p in ("sit", "duduk"):
            self.current_pose = "sit"
        elif p in ("stand", "berdiri"):
            self.current_pose = "stand"
        self.last_interaction_time = time.time()
        print(f"[Desktop Pet] Pose diubah ke: {self.current_pose}")

    def toggle_pose(self):
        new_pose = "sit" if self.current_pose == "stand" else "stand"
        self.set_pose(new_pose)

    def set_speaking(self, speaking: bool):
        self.is_speaking = speaking
        self.last_interaction_time = time.time()
        if not speaking:
            self.talk_frame_toggle = False

    def _build_candidates_for_outfit(self, prefix: str, pose: str, emo: str, var: str, want_talk: bool) -> list:
        cands = []
        # Prioritaskan varian terpilih (misal happy2), lalu fallback ke base (happy)
        emo_vars = [f"{emo}{var}", f"{emo}_{var}", emo] if var else [emo]

        if pose == "sit":
            if want_talk:
                for ev in emo_vars:
                    cands.append(f"{prefix}sit_{ev}_talk")
                cands.append(f"{prefix}sit_neutral_talk")
            for ev in emo_vars:
                cands.append(f"{prefix}sit_{ev}")
            cands.append(f"{prefix}sit_neutral")
            if want_talk:
                for ev in emo_vars:
                    cands.append(f"{prefix}{ev}_talk")
                cands.append(f"{prefix}neutral_talk")
            for ev in emo_vars:
                cands.append(f"{prefix}{ev}")
            cands.append(f"{prefix}neutral")
        else:
            if want_talk:
                for ev in emo_vars:
                    cands.append(f"{prefix}{ev}_talk")
                cands.append(f"{prefix}neutral_talk")
            for ev in emo_vars:
                cands.append(f"{prefix}{ev}")
            cands.append(f"{prefix}neutral")
        return cands

    def _resolve_sprite_key(self) -> str:
        """Memilih sprite terbaik berdasarkan outfit, pose, emosi, varian, dan fallback."""
        emo = self.current_emotion
        var = self.current_variant
        pose = self.current_pose
        outfit = self.current_outfit
        want_talk = self.is_speaking and self.talk_frame_toggle

        candidates = []
        if outfit != DEFAULT_OUTFIT:
            candidates.extend(self._build_candidates_for_outfit(f"{outfit}_", pose, emo, var, want_talk))

        candidates.extend(self._build_candidates_for_outfit("", pose, emo, var, want_talk))
        candidates.extend(self._build_candidates_for_outfit(f"{DEFAULT_OUTFIT}_", pose, emo, var, want_talk))

        for cand in candidates:
            if cand in self.raw_images:
                return cand
        return next(iter(self.raw_images.keys()))

    def _prepare_tk_image(self, sprite_key: str) -> ImageTk.PhotoImage:
        cache_key = (sprite_key, self.target_height)
        if cache_key in self.tk_cache:
            return self.tk_cache[cache_key]

        base = self.raw_images.get(sprite_key) or next(iter(self.raw_images.values()))
        orig_w, orig_h = base.size
        ratio = self.target_height / float(orig_h)
        new_w = max(1, int(orig_w * ratio))
        new_h = max(1, int(self.target_height))

        resized = base.resize((new_w, new_h), Image.Resampling.LANCZOS)

        r, g, b, a = resized.split()
        a_clean = a.point(lambda p: 255 if p >= 128 else 0)
        bg_layer = Image.new("RGBA", (new_w, new_h), (1, 1, 1, 255))
        sharp_cutout = Image.composite(Image.merge("RGBA", (r, g, b, a_clean)), bg_layer, a_clean)

        tk_img = ImageTk.PhotoImage(sharp_cutout)
        self.tk_cache[cache_key] = tk_img
        return tk_img

    def _render_current_frame(self, offset_y: int = 10):
        with self.lock:
            key = self._resolve_sprite_key()
            tk_img = self._prepare_tk_image(key)

        w, h = tk_img.width(), tk_img.height()
        canvas_h = h + 16
        if self.canvas.winfo_width() != w or self.canvas.winfo_height() != canvas_h:
            self.canvas.config(width=w, height=canvas_h)
            self.root.geometry(f"{w}x{canvas_h}")

        self.canvas.itemconfig(self.image_item, image=tk_img)
        self.canvas.coords(self.image_item, 0, offset_y)
        self._current_tk_ref = tk_img

    def _place_bottom_right(self):
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = self.canvas.winfo_reqwidth()
        win_h = self.canvas.winfo_reqheight()
        x = max(0, screen_w - win_w - 30)
        y = max(0, screen_h - win_h - 50)
        self.root.geometry(f"+{x}+{y}")

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{x}+{y}")

    def _build_context_menu(self):
        self.menu = tk.Menu(self.root, tearoff=0)

        outfit_menu = tk.Menu(self.menu, tearoff=0)
        for out_name in self.available_outfits:
            label = "Fantasy (Putri)" if out_name == "fantasy" else out_name.capitalize()
            outfit_menu.add_radiobutton(
                label=label,
                variable=self.outfit_var,
                value=out_name,
                command=lambda o=out_name: self.set_outfit(o)
            )
        self.menu.add_cascade(label="Ganti Pakaian", menu=outfit_menu)

        self.menu.add_command(label="Ganti Pose: Duduk / Berdiri", command=self.toggle_pose)
        self.menu.add_command(label="Toggle Auto-Duduk saat Diam (3m)", command=self._toggle_auto_sit)
        self.menu.add_separator()
        self.menu.add_command(label="Perbesar Sprite (+)", command=lambda: self._resize_by(40))
        self.menu.add_command(label="Perkecil Sprite (-)", command=lambda: self._resize_by(-40))
        self.menu.add_command(label="Toggle Always on Top", command=self._toggle_topmost)
        self.menu.add_command(label="Reload Folder Sprites", command=self.reload_sprites)
        self.menu.add_separator()
        self.menu.add_command(label="Tutup Liana", command=self._quit_app)

    def _show_context_menu(self, event):
        self.outfit_var.set(self.current_outfit)
        self.menu.tk_popup(event.x_root, event.y_root)

    def _toggle_auto_sit(self):
        self.auto_sit_idle = not self.auto_sit_idle
        print(f"[Desktop Pet] Auto-duduk saat idle: {'ON' if self.auto_sit_idle else 'OFF'}")

    def _resize_by(self, delta: int):
        self.target_height = max(180, min(900, self.target_height + delta))
        self._render_current_frame(offset_y=10)

    def _toggle_topmost(self):
        self.always_on_top = not self.always_on_top
        self.root.attributes("-topmost", self.always_on_top)

    def _quit_app(self):
        self.root.destroy()
        os._exit(0)

    def _tick_loop(self):
        now = time.time()
        offset_y = 10

        if (
            self.auto_sit_idle
            and self.current_pose == "stand"
            and not self.is_speaking
            and (now - self.last_interaction_time >= 180)
        ):
            self.current_pose = "sit"

        if self.is_speaking:
            if now - self.last_talk_tick >= 0.16:
                self.talk_frame_toggle = not self.talk_frame_toggle
                self.last_talk_tick = now
            offset_y = 6 if self.talk_frame_toggle else 10

        self._render_current_frame(offset_y=offset_y)
        self.root.after(50, self._tick_loop)

    def run(self):
        self.root.after(50, self._tick_loop)
        self.root.mainloop()