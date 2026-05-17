"""Modern Tkinter GUI for the CUB bird classifier (CustomTkinter UI).

Loads the model architecture and class names directly from the checkpoint,
classifies an uploaded bird image, and plays the call of any top-5
prediction via xeno-canto.
"""
from __future__ import annotations

import os
from threading import Thread
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
import torch
import torch.nn.functional as F
from PIL import Image

from birdclassifier import audio
from birdclassifier.checkpoint import load_checkpoint
from birdclassifier.inference import build_inference_transform


def pretty_class(name: str) -> str:
    """`014.Indigo_Bunting` -> `Indigo Bunting`."""
    base = name.split(".", 1)[-1] if "." in name else name
    return base.replace("_", " ").strip()


# ---------------------------------------------------------------------------
# Theme palette — colors are tuples (light, dark) so CustomTkinter handles
# the mode switch automatically.
# ---------------------------------------------------------------------------
ACCENT = ("#0EA5E9", "#38BDF8")          # sky-500 / sky-400
ACCENT_HOVER = ("#0284C7", "#0EA5E9")    # sky-600 / sky-500
SUCCESS = ("#10B981", "#34D399")         # emerald-500 / emerald-400
SUCCESS_BG = ("#ECFDF5", "#064E3B")      # very light / very dark green
DANGER = ("#EF4444", "#F87171")          # red-500 / red-400
DANGER_HOVER = ("#DC2626", "#EF4444")    # red-600 / red-500
SUBTLE_TEXT = ("#64748B", "#94A3B8")     # slate-500 / slate-400
CARD_BORDER = ("#E2E8F0", "#334155")     # slate-200 / slate-700
BAR_BG = ("#E2E8F0", "#1E293B")          # slate-200 / slate-800

CANVAS_W, CANVAS_H = 440, 320


class BirdClassifierGUI:
    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("Bird Species Classifier")
        self.root.geometry("1260x820")
        self.root.minsize(1100, 720)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[torch.nn.Module] = None
        self.classes: list[str] = []
        self.transform = build_inference_transform()
        self.current_image: Optional[Image.Image] = None
        self._photo: Optional[ctk.CTkImage] = None

        self._playing_btn: Optional[ctk.CTkButton] = None
        self._playing_species: Optional[str] = None

        self._build_ui()

    # ====================================================================== UI
    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()

        body = ctk.CTkFrame(self.root, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 12))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=3, uniform="cols")
        body.grid_columnconfigure(1, weight=2, uniform="cols")

        self._build_left_panel(body)
        self._build_right_panel(body)
        self._build_statusbar()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self.root, fg_color="transparent", height=84)
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 12))
        header.grid_columnconfigure(0, weight=1)

        text = ctk.CTkFrame(header, fg_color="transparent")
        text.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            text, text="Bird Species Classifier",
            font=ctk.CTkFont(size=28, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            text,
            text=f"Inference on {self.device.type.upper()} · 200 CUB species · audio via xeno-canto",
            font=ctk.CTkFont(size=13),
            text_color=SUBTLE_TEXT,
        ).pack(anchor="w", pady=(4, 0))

        # Theme toggle pinned right
        self.theme_btn = ctk.CTkSegmentedButton(
            header,
            values=["Light", "Dark"],
            command=self._on_theme_change,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.theme_btn.set("Dark")
        self.theme_btn.grid(row=0, column=1, sticky="e")

    def _build_left_panel(self, parent: ctk.CTkFrame) -> None:
        left = ctk.CTkFrame(parent, corner_radius=14, border_width=1, border_color=CARD_BORDER)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)

        # ---- Model card row -----------------------------------------------
        model_card = ctk.CTkFrame(left, fg_color="transparent")
        model_card.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 12))
        model_card.grid_columnconfigure(0, weight=1)

        row = ctk.CTkFrame(model_card, fg_color="transparent")
        row.grid(row=0, column=0, sticky="ew")
        row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            row, text="MODEL", font=ctk.CTkFont(size=11, weight="bold"),
            text_color=SUBTLE_TEXT,
        ).grid(row=0, column=0, sticky="w")
        self.model_status = ctk.CTkLabel(
            row, text="No checkpoint loaded",
            font=ctk.CTkFont(size=14),
            text_color=DANGER,
        )
        self.model_status.grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.load_btn = ctk.CTkButton(
            model_card, text="Load checkpoint",
            command=self.load_model,
            corner_radius=10, height=36,
            fg_color=DANGER, hover_color=DANGER_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.load_btn.grid(row=1, column=0, sticky="w", pady=(12, 0))

        # ---- Divider -------------------------------------------------------
        ctk.CTkFrame(left, height=1, fg_color=CARD_BORDER).grid(
            row=1, column=0, sticky="ew", padx=22, pady=8,
        )

        # ---- Image area ---------------------------------------------------
        image_block = ctk.CTkFrame(left, fg_color="transparent")
        image_block.grid(row=2, column=0, sticky="nsew", padx=22, pady=(8, 18))
        image_block.grid_columnconfigure(0, weight=1)
        image_block.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            image_block, text="IMAGE", font=ctk.CTkFont(size=11, weight="bold"),
            text_color=SUBTLE_TEXT,
        ).grid(row=0, column=0, sticky="w")

        self.image_holder = ctk.CTkFrame(
            image_block, width=CANVAS_W, height=CANVAS_H,
            corner_radius=12, fg_color=BAR_BG,
        )
        self.image_holder.grid(row=1, column=0, sticky="nsew", pady=(10, 14))
        self.image_holder.grid_propagate(False)
        self.image_holder.grid_columnconfigure(0, weight=1)
        self.image_holder.grid_rowconfigure(0, weight=1)
        self.image_label = ctk.CTkLabel(
            self.image_holder,
            text="No image loaded\n\nClick 'Upload image' to begin",
            font=ctk.CTkFont(size=13),
            text_color=SUBTLE_TEXT,
        )
        self.image_label.grid(row=0, column=0)

        buttons = ctk.CTkFrame(image_block, fg_color="transparent")
        buttons.grid(row=2, column=0, sticky="ew")
        buttons.grid_columnconfigure(0, weight=1, uniform="b")
        buttons.grid_columnconfigure(1, weight=1, uniform="b")

        self.upload_btn = ctk.CTkButton(
            buttons, text="Upload image",
            command=self.upload_image,
            corner_radius=10, height=40,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.upload_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.predict_btn = ctk.CTkButton(
            buttons, text="Classify",
            command=self.predict_image,
            corner_radius=10, height=40,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            state="disabled",
        )
        self.predict_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

    def _build_right_panel(self, parent: ctk.CTkFrame) -> None:
        right = ctk.CTkFrame(parent, corner_radius=14, border_width=1, border_color=CARD_BORDER)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(right, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 8))
        ctk.CTkLabel(
            header, text="RESULTS", font=ctk.CTkFont(size=11, weight="bold"),
            text_color=SUBTLE_TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            header, text="Top-5 species ranked by confidence",
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=(2, 0))

        ctk.CTkFrame(right, height=1, fg_color=CARD_BORDER).grid(
            row=1, column=0, sticky="ew", padx=22, pady=4,
        )

        self.results = ctk.CTkScrollableFrame(right, fg_color="transparent")
        self.results.grid(row=2, column=0, sticky="nsew", padx=14, pady=(8, 18))
        self.results.grid_columnconfigure(0, weight=1)
        self._render_placeholder()

    def _build_statusbar(self) -> None:
        self.statusbar = ctk.CTkFrame(self.root, fg_color="transparent", height=36)
        self.statusbar.grid(row=2, column=0, sticky="ew", padx=24, pady=(0, 14))
        self.statusbar.grid_columnconfigure(0, weight=1)

        self.status = ctk.CTkLabel(
            self.statusbar, text="Ready — load a checkpoint to begin.",
            anchor="w", font=ctk.CTkFont(size=12), text_color=SUBTLE_TEXT,
        )
        self.status.grid(row=0, column=0, sticky="ew")

        self.progress = ctk.CTkProgressBar(
            self.statusbar, mode="indeterminate", width=180, height=4,
        )

    # ====================================================================== Theme
    def _on_theme_change(self, value: str) -> None:
        ctk.set_appearance_mode(value.lower())

    # ====================================================================== Placeholders
    def _render_placeholder(self) -> None:
        for w in self.results.winfo_children():
            w.destroy()
        ctk.CTkLabel(
            self.results,
            text="\n\nTop-5 predictions will\nappear here after classification",
            font=ctk.CTkFont(size=13),
            text_color=SUBTLE_TEXT,
            justify="center",
        ).grid(row=0, column=0, pady=80)

    # ====================================================================== Actions
    def load_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pth *.pt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.status.configure(text="Loading model…")
            self.root.update_idletasks()
            model, classes, _ = load_checkpoint(path, device=self.device)
            self.model = model
            self.classes = classes or [f"class_{i}" for i in range(model.num_classes)]
            if not classes:
                messagebox.showwarning(
                    "Legacy checkpoint",
                    "Checkpoint has no embedded class names — labels will show as class_<idx>.",
                )
            self.model_status.configure(
                text=f"Loaded · {model.backbone_name} · {len(self.classes)} classes",
                text_color=SUCCESS,
            )
            self.load_btn.configure(text="Change checkpoint")
            self.status.configure(text=f"Model loaded: {os.path.basename(path)}")
            if self.current_image is not None:
                self.predict_btn.configure(state="normal")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{e}")
            self.status.configure(text="Error loading model.")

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
            self.status.configure(text=f"Image loaded: {os.path.basename(path)}")
            if self.model is not None:
                self.predict_btn.configure(state="normal")
            self._render_placeholder()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image:\n{e}")

    def _display_image(self, image: Image.Image) -> None:
        target_w, target_h = CANVAS_W - 12, CANVAS_H - 12
        scale = min(target_w / image.width, target_h / image.height)
        w, h = max(1, int(image.width * scale)), max(1, int(image.height * scale))
        resized = image.resize((w, h), Image.Resampling.LANCZOS)
        self._photo = ctk.CTkImage(light_image=resized, dark_image=resized, size=(w, h))
        self.image_label.configure(image=self._photo, text="")

    def predict_image(self) -> None:
        if self.model is None or self.current_image is None:
            messagebox.showwarning("Warning", "Load a model and an image first.")
            return
        self._toggle_progress(True)
        self.predict_btn.configure(state="disabled")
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

    # ====================================================================== Results
    def _render_results(self, top_i, top_p) -> None:
        self._toggle_progress(False)
        self.predict_btn.configure(state="normal")
        self._reset_audio_state()
        for w in self.results.winfo_children():
            w.destroy()

        top_name = pretty_class(self.classes[top_i[0]])
        self._render_top_card(top_name, float(top_p[0]))

        ctk.CTkLabel(
            self.results, text="OTHER POSSIBILITIES",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=SUBTLE_TEXT,
            anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=8, pady=(20, 8))

        for i, (idx, prob) in enumerate(list(zip(top_i, top_p))[1:], start=2):
            self._render_row(i, pretty_class(self.classes[idx]), float(prob))

        self.status.configure(text=f"Classified as {top_name} ({top_p[0]*100:.1f}%)")

    def _render_top_card(self, name: str, prob: float) -> None:
        card = ctk.CTkFrame(self.results, corner_radius=14, fg_color=SUCCESS_BG)
        card.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 0))
        card.grid_columnconfigure(0, weight=1)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.grid(row=0, column=0, sticky="ew", padx=18, pady=16)
        inner.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            inner, text="TOP PREDICTION", font=ctk.CTkFont(size=10, weight="bold"),
            text_color=SUCCESS, anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            inner, text=name, font=ctk.CTkFont(size=22, weight="bold"),
            text_color=SUCCESS, anchor="w", justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(2, 2))

        ctk.CTkLabel(
            inner, text=f"{prob*100:.1f}% confidence",
            font=ctk.CTkFont(size=13), text_color=SUCCESS, anchor="w",
        ).grid(row=2, column=0, sticky="w")

        btn = ctk.CTkButton(
            inner, text="▶  Play call",
            command=lambda: None,  # set below so we can reference `btn`
            corner_radius=10, height=34, width=140,
            fg_color=SUCCESS, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        btn.configure(command=lambda: self._on_play_clicked(btn, name))
        btn.grid(row=3, column=0, sticky="w", pady=(14, 0))

    def _render_row(self, row_idx: int, name: str, prob: float) -> None:
        frame = ctk.CTkFrame(self.results, fg_color="transparent")
        frame.grid(row=row_idx, column=0, sticky="ew", padx=8, pady=(0, 12))
        frame.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(frame, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            top, text=name, font=ctk.CTkFont(size=13), anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            top, text=f"{prob*100:.1f}%", font=ctk.CTkFont(size=12),
            text_color=SUBTLE_TEXT,
        ).grid(row=0, column=1, sticky="e", padx=(8, 8))

        btn = ctk.CTkButton(
            top, text="▶  Play", width=70, height=26,
            corner_radius=8,
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: None,
        )
        btn.configure(command=lambda: self._on_play_clicked(btn, name))
        btn.grid(row=0, column=2, sticky="e")

        # confidence bar
        bar_bg = ctk.CTkFrame(frame, height=6, corner_radius=3, fg_color=BAR_BG)
        bar_bg.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        bar_bg.grid_propagate(False)
        fill_width_pct = max(min(prob, 1.0), 0.02)
        fill = ctk.CTkFrame(
            bar_bg, height=6, corner_radius=3, fg_color=ACCENT,
        )
        fill.place(relx=0, rely=0, relwidth=fill_width_pct, relheight=1.0)

    # ====================================================================== Audio
    def _on_play_clicked(self, btn: ctk.CTkButton, species: str) -> None:
        if btn is self._playing_btn:
            self._stop_playback()
            return
        if self._playing_btn is not None:
            self._stop_playback()
        prev_text = btn.cget("text")
        btn.configure(text="…", state="disabled")
        self.status.configure(text=f"Fetching call for {species}…")
        Thread(target=self._fetch_audio_worker, args=(btn, species, prev_text), daemon=True).start()

    def _fetch_audio_worker(self, btn: ctk.CTkButton, species: str, idle_text: str) -> None:
        try:
            result = audio.fetch_and_cache_best(species)
            if result is None:
                self.root.after(0, self._on_audio_missing, btn, species, idle_text)
                return
            path, rec = result
            self.root.after(0, self._start_playback, btn, species, idle_text, path, rec)
        except Exception as e:
            self.root.after(0, self._on_audio_error, btn, species, idle_text, str(e))

    def _start_playback(self, btn: ctk.CTkButton, species: str, idle_text: str, path, rec: audio.Recording) -> None:
        try:
            audio.Player.play(path)
        except Exception as e:
            self._on_audio_error(btn, species, idle_text, str(e))
            return
        btn.configure(text="■  Stop", state="normal", fg_color=DANGER, hover_color=DANGER_HOVER)
        self._playing_btn = btn
        self._playing_btn_idle_text = idle_text
        self._playing_species = species
        self.status.configure(text=f"Playing {species} · xeno-canto #{rec.id} · quality {rec.quality}")
        self._schedule_playback_poll()

    def _schedule_playback_poll(self) -> None:
        if self._playing_btn is None:
            return
        if not audio.Player.is_playing():
            self._reset_audio_state()
            self.status.configure(text="Playback finished.")
            return
        self.root.after(500, self._schedule_playback_poll)

    def _stop_playback(self) -> None:
        audio.Player.stop()
        self._reset_audio_state()
        self.status.configure(text="Playback stopped.")

    def _reset_audio_state(self) -> None:
        if self._playing_btn is not None and self._playing_btn.winfo_exists():
            self._playing_btn.configure(
                text=getattr(self, "_playing_btn_idle_text", "▶  Play"),
                state="normal",
                fg_color=ACCENT, hover_color=ACCENT_HOVER,
            )
        self._playing_btn = None
        self._playing_species = None

    def _on_audio_missing(self, btn: ctk.CTkButton, species: str, idle_text: str) -> None:
        if btn.winfo_exists():
            btn.configure(text=idle_text, state="normal")
        self.status.configure(text=f"No recording found for {species}.")
        messagebox.showinfo("No audio", f"No recordings found on xeno-canto for {species}.")

    def _on_audio_error(self, btn: ctk.CTkButton, species: str, idle_text: str, msg: str) -> None:
        if btn.winfo_exists():
            btn.configure(text=idle_text, state="normal", fg_color=ACCENT, hover_color=ACCENT_HOVER)
        self._playing_btn = None
        self._playing_species = None
        self.status.configure(text=f"Audio error for {species}.")
        messagebox.showerror("Audio error", f"Could not play call for {species}:\n\n{msg}")

    # ====================================================================== Progress
    def _toggle_progress(self, show: bool) -> None:
        if show:
            self.progress.grid(row=0, column=1, sticky="e", padx=(12, 0))
            self.progress.start()
            self.status.configure(text="Classifying image…")
        else:
            self.progress.stop()
            self.progress.grid_forget()

    def _handle_error(self, msg: str) -> None:
        self._toggle_progress(False)
        self.predict_btn.configure(state="normal")
        messagebox.showerror("Prediction error", msg)
        self.status.configure(text="Error during classification.")


def main() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    app = BirdClassifierGUI(root)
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
