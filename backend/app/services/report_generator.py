"""Branded PDF biomechanics report generator using ReportLab."""

from __future__ import annotations

import html
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#172554")
ELECTRIC_BLUE = colors.HexColor("#3B82F6")
SLATE_LIGHT = colors.HexColor("#F1F5F9")
SLATE_BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")


def extract_keyframe_jpegs(
    video_path: Path,
    frame_indices: list[int],
    max_frames: int = 3,
) -> list[tuple[int, bytes]]:
    """Extract representative JPEG frames from annotated or source video for PDF embedding."""
    if not video_path.exists() or not frame_indices:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    extracted: list[tuple[int, bytes]] = []
    seen: set[int] = set()
    try:
        for idx in frame_indices:
            if idx in seen or idx < 0:
                continue
            seen.add(idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                if w > 480:
                    frame = cv2.resize(frame, (480, int(round(h * (480.0 / w)))))
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok_enc:
                    extracted.append((idx, buf.tobytes()))
            if len(extracted) >= max_frames:
                break
    finally:
        cap.release()
    return extracted


def generate_session_pdf_bytes(
    *,
    session: dict[str, Any],
    athlete: dict[str, Any],
    video_meta: dict[str, Any] | None,
    metrics: list[dict[str, Any]],
    joint_measurements: list[dict[str, Any]],
    phases: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    ai_explanation_text: str | None,
    keyframe_images: list[tuple[int, bytes]],
) -> bytes:
    """Build a complete, branded AthletiQ AI (Haverkie AI) PDF biomechanics report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"AthletiQ AI Report - {session.get('title', 'Session')}",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AthletiQTitle", parent=styles["Heading1"], fontSize=18, textColor=NAVY, spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "AthletiQSubtitle", parent=styles["Normal"], fontSize=9.5, textColor=ELECTRIC_BLUE, spaceAfter=10
    )
    h2_style = ParagraphStyle(
        "AthletiQH2", parent=styles["Heading2"], fontSize=12.5, textColor=NAVY, spaceBefore=10, spaceAfter=5
    )
    body_style = ParagraphStyle(
        "AthletiQBody", parent=styles["Normal"], fontSize=9, textColor=TEXT_DARK, leading=13
    )

    story: list[Any] = [
        Paragraph("ATHLETIQ AI — Movement & Biomechanics Report", title_style),
        Paragraph("Haverkie AI | Understand Movement. Improve Performance.", subtitle_style),
    ]

    if session.get("is_demo"):
        story.append(
            Paragraph(
                f"<b>NOTICE ({session.get('demo_label') or 'DEMO DATA'}):</b> Precomputed sample analysis for demonstration purposes.",
                body_style,
            )
        )
        story.append(Spacer(1, 6))

    cell_style = ParagraphStyle(
        "AthletiQCell", parent=styles["Normal"], fontSize=8.5, textColor=TEXT_DARK, leading=11
    )

    def _p(val: Any) -> Paragraph:
        return Paragraph(html.escape(str(val or "")), cell_style)

    # 1. Athlete & Session Summary Table
    overview_rows = [
        ["Athlete", _p(athlete.get("full_name", "Unknown")), "Sport / Activity", _p(f"{session.get('sport_name', '')} / {session.get('activity_name', '')}")],
        ["Session Title", _p(session.get("title", "")), "Analysis Date", _p(str(session.get("created_at", datetime.now(timezone.utc).isoformat()))[:19])],
        ["Camera Angle", _p(str(session.get("camera_angle", "unknown")).upper()), "Analysis Quality", _p(str(session.get("analysis_quality", "moderate")).upper())],
        ["2D Model", _p(session.get("model_2d_label", "N/A")), "3D Status", _p(session.get("model_3d_label", "Unavailable (2D Only)"))],
    ]
    if video_meta:
        overview_rows.append([
            "Video Spec",
            _p(f"{video_meta.get('width', 0)}x{video_meta.get('height', 0)} @ {video_meta.get('fps', 0)} FPS ({video_meta.get('duration_seconds', 0)}s)"),
            "Codec",
            _p(str(video_meta.get("codec", "unknown"))),
        ])

    t_over = Table(overview_rows, colWidths=[28 * mm, 64 * mm, 30 * mm, 56 * mm])
    t_over.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), SLATE_LIGHT),
            ("BACKGROUND", (2, 0), (2, -1), SLATE_LIGHT),
            ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_DARK),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.5, SLATE_BORDER),
            ("PADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.extend([t_over, Spacer(1, 8)])

    # 2. Key Performance Metrics (Measurements vs Estimates clearly tagged)
    story.append(Paragraph("Key Biomechanical Metrics", h2_style))
    metric_rows = [["Metric", "Measured Value", "Unit", "Type", "Confidence"]]
    for m in metrics:
        metric_rows.append([
            str(m.get("label", m.get("metric_key"))),
            str(m.get("value", "")),
            str(m.get("unit", "")),
            "Estimate" if m.get("is_estimate") else "Measured",
            str(m.get("confidence_level", "high")).upper(),
        ])
    t_met = Table(metric_rows, colWidths=[66 * mm, 28 * mm, 24 * mm, 28 * mm, 32 * mm])
    t_met.setStyle(_header_table_style())
    story.extend([t_met, Spacer(1, 8)])

    # 3. Joint Angle Measurements
    if joint_measurements:
        story.append(Paragraph("Joint-Angle Measurements (2D Image Plane unless noted)", h2_style))
        j_rows = [["Joint", "Min", "Max", "Mean", "ROM", "Valid %"]]
        for j in joint_measurements:
            j_rows.append([
                str(j.get("label", j.get("joint_name"))),
                f"{j['min_value']}°",
                f"{j['max_value']}°",
                f"{j['mean_value']}°",
                f"{j['rom_value']}°",
                f"{j['valid_frame_pct']}%",
            ])
        t_j = Table(j_rows, colWidths=[68 * mm, 22 * mm, 22 * mm, 22 * mm, 22 * mm, 22 * mm])
        t_j.setStyle(_header_table_style())
        story.extend([t_j, Spacer(1, 8)])

    # 4. Movement Phases
    if phases:
        story.append(Paragraph(f"Detected Movement Phases ({len(phases)} total)", h2_style))
        p_rows = [["Rep", "Phase", "Frames", "Duration (ms)", "Confidence"]]
        for p in phases[:16]:
            p_rows.append([
                str(p.get("repetition_number") or "-"),
                str(p["phase_name"]),
                f"{p['start_frame']} - {p['end_frame']}",
                f"{p['duration_ms']}",
                f"{p['detection_confidence']:.2f}",
            ])
        t_p = Table(p_rows, colWidths=[18 * mm, 58 * mm, 40 * mm, 34 * mm, 28 * mm])
        t_p.setStyle(_header_table_style())
        story.extend([t_p, Spacer(1, 8)])

    # 5. Technique Observations
    if observations:
        story.append(Paragraph("Traceable Technique Observations", h2_style))
        for obs in observations:
            frames_txt = (
                f" (frames {obs['start_frame']}–{obs['end_frame']})"
                if obs.get("start_frame") is not None
                else ""
            )
            story.append(
                Paragraph(
                    f"<b>[{str(obs.get('severity', 'info')).upper()}] {obs['title']}{frames_txt}:</b> {obs['description']}",
                    body_style,
                )
            )
            story.append(Spacer(1, 3))

    # 6. Annotated Keyframes
    if keyframe_images:
        story.append(Paragraph("Selected Video Keyframes", h2_style))
        img_cells: list[Any] = []
        cap_cells: list[Any] = []
        for frame_idx, jpg_bytes in keyframe_images[:3]:
            im = Image(io.BytesIO(jpg_bytes), width=54 * mm, height=40 * mm, kind="proportional")
            img_cells.append(im)
            cap_cells.append(Paragraph(f"Frame {frame_idx}", body_style))
        t_img = Table([img_cells, cap_cells])
        t_img.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.extend([t_img, Spacer(1, 8)])

    # 7. AI-Assisted Interpretation (Explicitly Distinguished)
    if ai_explanation_text:
        story.append(Paragraph("AI-Assisted Interpretation (Optional Narrative Layer)", h2_style))
        clean_text = ai_explanation_text.replace("### ", "").replace("#### ", "").replace("**", "")
        for para in clean_text.split("\n"):
            if para.strip():
                story.append(Paragraph(para.strip(), body_style))
        story.append(Spacer(1, 6))

    # 8. Known Limitations
    story.append(Paragraph("Methodology & Known Limitations", h2_style))
    limitations = [
        "1. 2D joint angles are measured in the camera image plane and depend on camera orthogonality.",
        "2. Any 3D skeleton coordinates are uncalibrated monocular root-relative estimates and do not represent physical meters/centimeters.",
        "3. This report supports coaching review only and does not provide medical diagnosis or clinical injury-risk prediction.",
    ]
    for lim in limitations:
        story.append(Paragraph(lim, body_style))

    doc.build(story)
    return buf.getvalue()


def _header_table_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, SLATE_BORDER),
        ("PADDING", (0, 0), (-1, -1), 4),
    ])

