"""Tkinter GUI for the CUB bird classifier.

Loads the model architecture and class names directly from the checkpoint
(saved by `model.py`), so it works correctly for all 200 classes and any
supported backbone.
"""
from __future__ import annotations

import os
import tkinter as tk
from threading import Thread
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image, ImageTk

from birdclassifier import audio
from birdclassifier.checkpoint import load_checkpoint
from birdclassifier.inference import build_inference_transform


def pretty_class(name: str) -> str:
    """`014.Indigo_Bunting` -> `Indigo Bunting`."""
    base = name.split(".", 1)[-1] if "." in name else name
    return base.replace("_", " ").strip()


class BirdClassifierGUI:
    PALETTE = {
        "bg": "#f0f2f5",
        "card": "#ffffff",
        "primary": "#2980b9",
        "primary_hover": "#3498db",
        "danger": "#c0392b",
        "danger_hover": "#e74c3c",
        "text": "#2c3e50",
        "muted": "#7f8c8d",
        "accent": "#27ae60",
        "accent_bg": "#e8f5e8",
    }

    CANVAS_W, CANVAS_H = 420, 320

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CUB Bird Species Classifier")
        self.root.geometry("1200x780")
        self.root.configure(bg=self.PALETTE["bg"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[torch.nn.Module] = None
        self.classes: list[str] = []
        self.transform = build_inference_transform()
        self.current_image: Optional[Image.Image] = None
        self._photo: Optional[ImageTk.PhotoImage] = None

        # Audio state: which button (tk.Button) is currently playing, if any.
        self._playing_btn: Optional[tk.Button] = None
        self._playing_species: Optional[str] = None

        self._setup_styles()
        self._build_ui()

    # ------------------------------------------------------------------ ui
    def _setup_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        p = self.PALETTE
        style.configure("Title.TLabel", font=("Segoe UI", 24, "bold"), background=p["bg"], foreground=p["text"])
        style.configure("Subtitle.TLabel", font=("Segoe UI", 12), background=p["bg"], foreground=p["muted"])
        style.configure("Primary.TButton", font=("Segoe UI", 11, "bold"), relief="flat", borderwidth=0, padding=8)
        style.map("Primary.TButton",
                  background=[("active", p["primary_hover"]), ("!active", p["primary"])],
                  foreground=[("!active", "white"), ("active", "white")])
        style.configure("Danger.TButton", font=("Segoe UI", 11, "bold"), relief="flat", borderwidth=0, padding=8)
        style.map("Danger.TButton",
                  background=[("active", p["danger_hover"]), ("!active", p["danger"])],
                  foreground=[("!active", "white"), ("active", "white")])

    def _build_ui(self) -> None:
        p = self.PALETTE
        main = tk.Frame(self.root, bg=p["bg"], padx=20, pady=20)
        main.pack(fill="both", expand=True)

        # Header
        header = tk.Frame(main, bg=p["bg"])
        header.pack(fill="x", pady=(0, 20))
        ttk.Label(header, text="Bird Species Classifier", style="Title.TLabel").pack()
        ttk.Label(header, text=f"Inference on {self.device.type.upper()} | drop an image and classify",
                  style="Subtitle.TLabel").pack(pady=(4, 0))

        content = tk.Frame(main, bg=p["bg"])
        content.pack(fill="both", expand=True)

        self._build_left_panel(content)
        self._build_right_panel(content)

        # Status bar
        self.status = tk.Label(
            main, text="Load a model checkpoint to begin.",
            font=("Segoe UI", 10), bg=p["bg"], fg=p["muted"], anchor="w",
        )
        self.status.pack(fill="x", pady=(12, 0))

        self.progress = ttk.Progressbar(main, mode="indeterminate", length=300)

    def _build_left_panel(self, parent: tk.Frame) -> None:
        p = self.PALETTE
        left = tk.Frame(parent, bg=p["card"], relief="flat", bd=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        # Model card
        model_box = tk.Frame(left, bg=p["card"], padx=20, pady=15)
        model_box.pack(fill="x")
        tk.Label(model_box, text="Model", font=("Segoe UI", 12, "bold"),
                 bg=p["card"], fg=p["text"]).pack(anchor="w")
        self.model_status = tk.Label(
            model_box, text="No model loaded", font=("Segoe UI", 11),
            bg=p["card"], fg=p["danger"],
        )
        self.model_status.pack(anchor="w", pady=(4, 8))
        ttk.Button(model_box, text="Load checkpoint…", style="Danger.TButton",
                   command=self.load_model).pack(anchor="w")

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=10)

        # Image card
        img_box = tk.Frame(left, bg=p["card"], padx=20, pady=15)
        img_box.pack(fill="both", expand=True)
        tk.Label(img_box, text="Image", font=("Segoe UI", 12, "bold"),
                 bg=p["card"], fg=p["text"]).pack(anchor="w")

        self.canvas = tk.Canvas(img_box, width=self.CANVAS_W, height=self.CANVAS_H,
                                bg="#ecf0f1", relief="sunken", bd=1, highlightthickness=0)
        self.canvas.pack(pady=10)
        self.canvas.create_text(
            self.CANVAS_W // 2, self.CANVAS_H // 2,
            text="No image loaded\nClick 'Upload image' below",
            font=("Segoe UI", 13), fill=p["muted"], justify="center",
        )

        btns = tk.Frame(img_box, bg=p["card"])
        btns.pack(pady=6)
        ttk.Button(btns, text="Upload image", style="Primary.TButton",
                   command=self.upload_image).pack(side="left", padx=(0, 8))
        self.predict_btn = ttk.Button(btns, text="Classify", style="Primary.TButton",
                                      command=self.predict_image, state="disabled")
        self.predict_btn.pack(side="left")

    def _build_right_panel(self, parent: tk.Frame) -> None:
        p = self.PALETTE
        right = tk.Frame(parent, bg=p["card"], relief="flat", bd=1, width=360)
        right.pack(side="right", fill="both", padx=(12, 0))
        right.pack_propagate(False)

        header = tk.Frame(right, bg=p["card"], padx=20, pady=15)
        header.pack(fill="x")
        tk.Label(header, text="Results", font=("Segoe UI", 12, "bold"),
                 bg=p["card"], fg=p["text"]).pack(anchor="w")
        ttk.Separator(right, orient="horizontal").pack(fill="x")

        self.results = tk.Frame(right, bg=p["card"], padx=20, pady=15)
        self.results.pack(fill="both", expand=True)
        self._render_placeholder()

    def _render_placeholder(self) -> None:
        for w in self.results.winfo_children():
            w.destroy()
        tk.Label(
            self.results,
            text="Top-5 predictions\nwill appear here\nafter classification",
            font=("Segoe UI", 12), bg=self.PALETTE["card"], fg=self.PALETTE["muted"],
            justify="center",
        ).pack(expand=True)

    # ------------------------------------------------------------------ actions
    def load_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pth *.pt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.status.config(text="Loading model…")
            self.root.update_idletasks()
            model, classes, _ = load_checkpoint(path, device=self.device)
            self.model = model
            self.classes = classes or [f"class_{i}" for i in range(model.num_classes)]
            if not classes:
                messagebox.showwarning(
                    "Legacy checkpoint",
                    "Checkpoint has no embedded class names — labels will show as class_<idx>.\n"
                    "Retrain with the new model.py to get readable names.",
                )
            self.model_status.config(text=f"Loaded ({model.backbone_name}, {len(self.classes)} classes)",
                                     fg=self.PALETTE["accent"])
            self.status.config(text=f"Model loaded: {os.path.basename(path)}")
            if self.current_image is not None:
                self.predict_btn.config(state="normal")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{e}")
            self.status.config(text="Error loading model.")

    def upload_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
            self.current_image = img
            self._display_image(img)
            self.status.config(text=f"Image loaded: {os.path.basename(path)}")
            if self.model is not None:
                self.predict_btn.config(state="normal")
            self._render_placeholder()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image:\n{e}")

    def _display_image(self, image: Image.Image) -> None:
        scale = min(self.CANVAS_W / image.width, self.CANVAS_H / image.height)
        w, h = int(image.width * scale), int(image.height * scale)
        resized = image.resize((w, h), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(
            (self.CANVAS_W - w) // 2, (self.CANVAS_H - h) // 2,
            anchor="nw", image=self._photo,
        )

    def predict_image(self) -> None:
        if self.model is None or self.current_image is None:
            messagebox.showwarning("Warning", "Load a model and an image first.")
            return
        self._toggle_progress(True)
        self.predict_btn.config(state="disabled")
        Thread(target=self._predict_worker, daemon=True).start()

    def _predict_worker(self) -> None:
        try:
            tensor = self.transform(self.current_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = F.softmax(logits, dim=1)
            k = min(5, probs.shape[1])
            top_p, top_i = torch.topk(probs, k, dim=1)
            top_p = top_p.squeeze(0).cpu().numpy()
            top_i = top_i.squeeze(0).cpu().numpy()
            self.root.after(0, self._render_results, top_i, top_p)
        except Exception as e:
            self.root.after(0, self._handle_error, str(e))

    def _render_results(self, top_i, top_p) -> None:
        p = self.PALETTE
        self._toggle_progress(False)
        self.predict_btn.config(state="normal")
        self._reset_audio_state()
        for w in self.results.winfo_children():
            w.destroy()

        # Top-1 card
        top_name = pretty_class(self.classes[top_i[0]])
        card = tk.Frame(self.results, bg=p["accent_bg"], relief="flat", bd=0, padx=14, pady=12)
        card.pack(fill="x", pady=(0, 12))
        tk.Label(card, text="Top prediction", font=("Segoe UI", 10), bg=p["accent_bg"], fg=p["muted"]).pack(anchor="w")
        tk.Label(card, text=top_name, font=("Segoe UI", 15, "bold"),
                 bg=p["accent_bg"], fg=p["accent"]).pack(anchor="w", pady=(2, 4))
        tk.Label(card, text=f"{top_p[0]*100:.1f}% confidence", font=("Segoe UI", 11),
                 bg=p["accent_bg"], fg=p["accent"]).pack(anchor="w")
        self._make_play_button(card, top_name, bg=p["accent_bg"]).pack(anchor="w", pady=(8, 0))

        # Other predictions
        tk.Label(self.results, text="Other possibilities", font=("Segoe UI", 10, "bold"),
                 bg=p["card"], fg=p["text"]).pack(anchor="w", pady=(8, 6))
        for idx, prob in list(zip(top_i, top_p))[1:]:
            self._render_row(pretty_class(self.classes[idx]), float(prob))

        self.status.config(text=f"Classified as {top_name} ({top_p[0]*100:.1f}%)")

    def _render_row(self, name: str, prob: float) -> None:
        p = self.PALETTE
        row = tk.Frame(self.results, bg=p["card"])
        row.pack(fill="x", pady=3)
        tk.Label(row, text=name, font=("Segoe UI", 10), bg=p["card"], fg=p["text"]).pack(side="left")
        self._make_play_button(row, name, bg=p["card"]).pack(side="right", padx=(8, 0))
        tk.Label(row, text=f"{prob*100:.1f}%", font=("Segoe UI", 10),
                 bg=p["card"], fg=p["muted"]).pack(side="right")
        bar_bg = tk.Frame(self.results, bg="#ecf0f1", height=4)
        bar_bg.pack(fill="x")
        tk.Frame(bar_bg, bg=p["primary"], height=4, width=int(max(prob, 0.0) * 320)).pack(side="left")

    # ------------------------------------------------------------------ audio
    def _make_play_button(self, parent: tk.Widget, species: str, bg: str) -> tk.Button:
        btn = tk.Button(
            parent, text="▶ Play call", font=("Segoe UI", 9),
            bg=bg, fg=self.PALETTE["primary"], activeforeground=self.PALETTE["primary_hover"],
            relief="flat", bd=0, cursor="hand2", padx=4, pady=2,
        )
        btn.config(command=lambda: self._on_play_clicked(btn, species))
        return btn

    def _on_play_clicked(self, btn: tk.Button, species: str) -> None:
        if btn is self._playing_btn:
            self._stop_playback()
            return
        if self._playing_btn is not None:
            self._stop_playback()
        btn.config(text="… loading", state="disabled")
        self.status.config(text=f"Fetching call for {species}…")
        Thread(target=self._fetch_audio_worker, args=(btn, species), daemon=True).start()

    def _fetch_audio_worker(self, btn: tk.Button, species: str) -> None:
        try:
            result = audio.fetch_and_cache_best(species)
            if result is None:
                self.root.after(0, self._on_audio_missing, btn, species)
                return
            path, rec = result
            self.root.after(0, self._start_playback, btn, species, path, rec)
        except Exception as e:
            self.root.after(0, self._on_audio_error, btn, species, str(e))

    def _start_playback(self, btn: tk.Button, species: str, path, rec: audio.Recording) -> None:
        try:
            audio.Player.play(path)
        except Exception as e:
            self._on_audio_error(btn, species, str(e))
            return
        btn.config(text="■ Stop", state="normal", fg=self.PALETTE["danger"])
        self._playing_btn = btn
        self._playing_species = species
        self.status.config(text=f"Playing {species} (xeno-canto #{rec.id}, quality {rec.quality})")
        self._schedule_playback_poll()

    def _schedule_playback_poll(self) -> None:
        if self._playing_btn is None:
            return
        if not audio.Player.is_playing():
            self._reset_audio_state()
            self.status.config(text="Playback finished.")
            return
        self.root.after(500, self._schedule_playback_poll)

    def _stop_playback(self) -> None:
        audio.Player.stop()
        self._reset_audio_state()
        self.status.config(text="Playback stopped.")

    def _reset_audio_state(self) -> None:
        if self._playing_btn is not None and self._playing_btn.winfo_exists():
            self._playing_btn.config(text="▶ Play call", state="normal", fg=self.PALETTE["primary"])
        self._playing_btn = None
        self._playing_species = None

    def _on_audio_missing(self, btn: tk.Button, species: str) -> None:
        if btn.winfo_exists():
            btn.config(text="▶ Play call", state="normal")
        self.status.config(text=f"No xeno-canto recording found for {species}.")
        messagebox.showinfo("No audio", f"No recordings found on xeno-canto for {species}.")

    def _on_audio_error(self, btn: tk.Button, species: str, msg: str) -> None:
        if btn.winfo_exists():
            btn.config(text="▶ Play call", state="normal")
        self._playing_btn = None
        self._playing_species = None
        self.status.config(text=f"Audio error for {species}.")
        messagebox.showerror("Audio error", f"Could not play call for {species}:\n{msg}")

    def _handle_error(self, msg: str) -> None:
        self._toggle_progress(False)
        self.predict_btn.config(state="normal")
        messagebox.showerror("Prediction error", msg)
        self.status.config(text="Error during classification.")

    def _toggle_progress(self, show: bool) -> None:
        if show:
            self.progress.pack(fill="x", pady=(6, 0))
            self.progress.start(10)
            self.status.config(text="Classifying image…")
        else:
            self.progress.stop()
            self.progress.pack_forget()


def main() -> None:
    root = tk.Tk()
    BirdClassifierGUI(root)
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")

    def _on_close() -> None:
        try:
            audio.Player.stop()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
