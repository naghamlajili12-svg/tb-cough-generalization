from __future__ import annotations

import csv
import sys
import wave
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "zambia_raw_sample"


def card(title: str, value: str, note: str = "") -> QFrame:
    frame = QFrame()
    frame.setObjectName("metricCard")
    layout = QVBoxLayout(frame)
    heading = QLabel(title)
    heading.setObjectName("muted")
    number = QLabel(value)
    number.setObjectName("metricValue")
    detail = QLabel(note)
    detail.setObjectName("muted")
    layout.addWidget(heading)
    layout.addWidget(number)
    layout.addWidget(detail)
    return frame


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CoughTB Research")
        self.resize(1180, 760)
        self.setMinimumSize(960, 640)
        self.selected_audio: Path | None = None

        shell = QWidget()
        root = QHBoxLayout(shell)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(230)
        side = QVBoxLayout(sidebar)
        brand = QLabel("CoughTB")
        brand.setObjectName("brand")
        subtitle = QLabel("RESEARCH PLATFORM")
        subtitle.setObjectName("sidebarCaption")
        side.addWidget(brand)
        side.addWidget(subtitle)
        side.addSpacing(28)

        self.stack = QStackedWidget()
        pages = [
            ("Overview", self.overview_page()),
            ("Audio analysis", self.audio_page()),
            ("Evaluation", self.evaluation_page()),
            ("About project", self.about_page()),
        ]
        for index, (name, page) in enumerate(pages):
            button = QPushButton(name)
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setChecked(index == 0)
            button.clicked.connect(lambda checked=False, i=index: self.navigate(i))
            side.addWidget(button)
            self.nav_buttons.append(button) if hasattr(self, "nav_buttons") else None
            if not hasattr(self, "nav_buttons"):
                self.nav_buttons = [button]
            self.stack.addWidget(page)

        side.addStretch()
        version = QLabel("Research prototype • v0.1")
        version.setObjectName("sidebarCaption")
        side.addWidget(version)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(30, 26, 30, 26)
        content_layout.addWidget(self.stack)

        root.addWidget(sidebar)
        root.addWidget(content, 1)
        self.setCentralWidget(shell)
        self.apply_theme()

    def navigate(self, index: int):
        self.stack.setCurrentIndex(index)
        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)

    def page_heading(self, title: str, description: str) -> QVBoxLayout:
        layout = QVBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("pageTitle")
        description_label = QLabel(description)
        description_label.setObjectName("muted")
        description_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(description_label)
        layout.addSpacing(20)
        return layout

    def overview_page(self):
        page = QWidget()
        layout = self.page_heading(
            "Research overview",
            "Cross-dataset evaluation of cough audio models for tuberculosis screening research.",
        )
        metrics = QHBoxLayout()
        metrics.addWidget(card("Zambia pilot patients", "14", "7 TB+ • 7 TB−"))
        metrics.addWidget(card("Detected cough clips", "79", "Audio Recorder device"))
        metrics.addWidget(card("Time-frequency ROC-AUC", "0.714", "Exploratory 5-fold CV"))
        metrics.addWidget(card("CLAP ROC-AUC", "0.306", "Exploratory 5-fold CV"))
        layout.addLayout(metrics)
        layout.addSpacing(18)

        notice = QFrame()
        notice.setObjectName("notice")
        notice_layout = QVBoxLayout(notice)
        notice_title = QLabel("Scientific interpretation")
        notice_title.setObjectName("sectionTitle")
        notice_body = QLabel(
            "The current Zambia result is a technical smoke test on only 14 patients. "
            "It is not a clinically validated TB test and must not be used for diagnosis. "
            "External validation on independent datasets and devices remains essential."
        )
        notice_body.setWordWrap(True)
        notice_layout.addWidget(notice_title)
        notice_layout.addWidget(notice_body)
        layout.addWidget(notice)
        layout.addSpacing(16)

        next_title = QLabel("Project workflow")
        next_title.setObjectName("sectionTitle")
        layout.addWidget(next_title)
        for line in (
            "01  Dataset audit and patient-level metadata validation",
            "02  Audio preprocessing and cough segmentation",
            "03  CLAP / time-frequency feature extraction",
            "04  Leakage-safe training and external validation",
            "05  Model export and standalone desktop packaging",
        ):
            item = QLabel(line)
            item.setObjectName("workflowItem")
            layout.addWidget(item)
        layout.addStretch()
        page.setLayout(layout)
        return page

    def audio_page(self):
        page = QWidget()
        layout = self.page_heading(
            "Audio analysis",
            "Select a cough recording to inspect its basic properties. Model inference will be enabled after a validated model is exported.",
        )
        panel = QFrame()
        panel.setObjectName("panel")
        panel_layout = QVBoxLayout(panel)
        panel_title = QLabel("Input recording")
        panel_title.setObjectName("sectionTitle")
        panel_layout.addWidget(panel_title)

        self.file_label = QLabel("No audio file selected")
        self.file_label.setObjectName("fileLabel")
        self.file_label.setWordWrap(True)
        panel_layout.addWidget(self.file_label)

        choose = QPushButton("Choose WAV file")
        choose.setObjectName("primaryButton")
        choose.clicked.connect(self.choose_audio)
        panel_layout.addWidget(choose, alignment=Qt.AlignLeft)

        self.audio_info = QLabel("Supported input: WAV audio")
        self.audio_info.setObjectName("muted")
        panel_layout.addWidget(self.audio_info)

        self.analyze_button = QPushButton("Run analysis")
        self.analyze_button.setEnabled(False)
        self.analyze_button.setToolTip("Available after the validated inference model is integrated.")
        panel_layout.addWidget(self.analyze_button, alignment=Qt.AlignLeft)

        explanation = QLabel(
            "The interface does not generate a disease prediction yet. "
            "We will connect this screen to the final preprocessing and trained model only after "
            "patient-level and external validation are completed."
        )
        explanation.setObjectName("warningText")
        explanation.setWordWrap(True)
        panel_layout.addWidget(explanation)
        layout.addWidget(panel)
        layout.addStretch()
        page.setLayout(layout)
        return page

    def choose_audio(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select cough recording", "", "WAV audio (*.wav)"
        )
        if not filename:
            return
        path = Path(filename)
        try:
            with wave.open(str(path), "rb") as wav:
                rate = wav.getframerate()
                channels = wav.getnchannels()
                frames = wav.getnframes()
                duration = frames / rate if rate else 0
        except (wave.Error, OSError) as exc:
            QMessageBox.warning(self, "Invalid audio", f"Could not read this WAV file:\n{exc}")
            return
        self.selected_audio = path
        self.file_label.setText(path.name)
        self.audio_info.setText(
            f"Duration: {duration:.2f} s   •   Sample rate: {rate:,} Hz   •   Channels: {channels}"
        )

    def evaluation_page(self):
        page = QWidget()
        layout = self.page_heading(
            "Evaluation results",
            "Previously generated patient-level Zambia pilot results.",
        )
        panel = QFrame()
        panel.setObjectName("panel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(QLabel("Zambia raw-audio pilot"))
        result_file = RESULTS / "patient_level_results.csv"
        if result_file.exists():
            with result_file.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                label = QLabel(
                    f"{row['feature_type'].upper()}   |   ROC-AUC: {float(row['roc_auc']):.4f}   |   "
                    f"Patients: {row['n_patients']}   |   Features: {row['n_features']}"
                )
                label.setObjectName("workflowItem")
                panel_layout.addWidget(label)
        else:
            panel_layout.addWidget(QLabel("No evaluation summary found in the project results folder."))
        caveat = QLabel(
            "Exploratory result only. Small sample size (n=14); not an estimate of clinical performance."
        )
        caveat.setObjectName("warningText")
        caveat.setWordWrap(True)
        panel_layout.addWidget(caveat)
        layout.addWidget(panel)
        layout.addStretch()
        page.setLayout(layout)
        return page

    def about_page(self):
        page = QWidget()
        layout = self.page_heading(
            "About the project",
            "Why ML-based cough models do not generalize.",
        )
        body = QLabel(
            "Research question\n"
            "Do cough-audio classifiers learn disease-related acoustic patterns, or do they rely "
            "on recording-device, site, and acquisition shortcuts?\n\n"
            "Main analyses\n"
            "• Cross-dataset generalization (CODA, TBscreen, Zambia/CIDRZ)\n"
            "• Classical machine learning and deep learning comparisons\n"
            "• Clinical-variable baseline\n"
            "• Device and site bias analysis\n\n"
            "This software is a research prototype, not a medical device or diagnostic system."
        )
        body.setObjectName("bodyText")
        body.setWordWrap(True)
        layout.addWidget(body)
        layout.addStretch()
        page.setLayout(layout)
        return page

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #F4F7FB; color: #17243A; font-family: 'Segoe UI'; font-size: 14px; }
            #sidebar { background: #101D32; }
            #brand { color: #FFFFFF; font-size: 27px; font-weight: 700; padding-left: 8px; }
            #sidebarCaption { color: #9FB0C8; font-size: 10px; letter-spacing: 1px; padding-left: 10px; }
            #navButton { color: #D7E1EF; background: transparent; border: 0; text-align: left; padding: 13px 14px; border-radius: 8px; }
            #navButton:checked, #navButton:hover { background: #213652; color: white; }
            #pageTitle { font-size: 29px; font-weight: 700; color: #14243B; }
            #muted { color: #66758B; }
            #metricCard, #panel { background: white; border: 1px solid #E0E7F0; border-radius: 12px; padding: 12px; }
            #metricValue { color: #087E8B; font-size: 30px; font-weight: 700; }
            #notice { background: #E8F3F5; border: 1px solid #C9E2E5; border-radius: 12px; padding: 12px; }
            #sectionTitle { font-size: 17px; font-weight: 700; }
            #workflowItem { background: white; border: 1px solid #E0E7F0; border-radius: 8px; padding: 11px; margin-bottom: 5px; }
            #primaryButton { background: #087E8B; color: white; border: 0; border-radius: 8px; padding: 11px 18px; font-weight: 600; }
            #primaryButton:hover { background: #066B76; }
            #primaryButton:disabled { background: #AAB8C7; }
            #fileLabel { font-weight: 600; padding: 10px 0; }
            #warningText { color: #8A5B12; background: #FFF5DF; border-radius: 8px; padding: 12px; }
            #bodyText { font-size: 16px; line-height: 1.5; }
        """)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("CoughTB Research")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
