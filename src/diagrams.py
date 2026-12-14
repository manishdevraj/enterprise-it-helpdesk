"""Architecture diagram generator for ITAssist (Task 1 — zero Graphviz dependency).

Uses `matplotlib.patches` to render `outputs/figures/architecture.png` depicting
all 8 unified components and Planner–Worker–Verifier separation boundaries.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_ARCH_PATH = (
    Path(__file__).resolve().parent.parent / "outputs" / "figures" / "architecture.png"
)


def generate_architecture_diagram(output_path: Path | str = DEFAULT_ARCH_PATH) -> Path:
    """Render the 8-component ITAssist unified architecture diagram as a high-DPI PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.5, 8.6), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Title banner
    ax.text(
        50,
        59.6,
        "ITAssist — Unified Hybrid Conversational AI Architecture (8 Components | Planner–Worker–Verifier)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        50,
        57.2,
        "Single Unified Engine (src/assistant.py: HybridAssistant)  |  Strict State-vs-Memory Isolation  |  Untrusted KB Sandboxing",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#475569",
    )

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str,
        face: str,
        edge: str,
        badge: str = "",
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.8,
        )
        ax.add_patch(box)
        if badge:
            ax.text(
                x + w - 0.8,
                y + h - 0.9,
                badge,
                ha="right",
                va="top",
                fontsize=7.2,
                fontweight="bold",
                color=edge,
            )
        ax.text(
            x + w / 2.0,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=7.8,
            color="#334155",
        )

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        label: str = "",
        color: str = "#334155",
        rad: float = 0.0,
        style: str = "-",
        label_offset: tuple[float, float] = (0.0, 0.8),
    ) -> None:
        arr = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=6,head_width=3.5",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=1.5,
            linestyle=style,
        )
        ax.add_patch(arr)
        if label:
            mx = (p1[0] + p2[0]) / 2.0 + label_offset[0]
            my = (p1[1] + p2[1]) / 2.0 + label_offset[1]
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="center",
                fontsize=7.3,
                color=color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            )

    # Outer Unified Engine Container
    outer = FancyBboxPatch(
        (2.0, 11.0),
        96.0,
        44.0,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        facecolor="#f8fafc",
        edgecolor="#94a3b8",
        linewidth=1.4,
        linestyle="--",
    )
    ax.add_patch(outer)
    ax.text(
        3.5,
        53.8,
        "Unified HybridAssistant (src/assistant.py)",
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#475569",
    )

    # Component 1: Intent Router (Top-Left)
    draw_box(
        4.5,
        41.5,
        24.0,
        10.0,
        "1. Intent Router & Control Intercept",
        "Priority confirm/deny/cancel/reset\nHybrid NLU (Regex + LLM JSON)",
        face="#eff6ff",
        edge="#2563eb",
        badge="PLANNER",
    )

    # Component 2: Deterministic State Manager (Top-Center)
    draw_box(
        35.5,
        41.5,
        27.0,
        10.0,
        "2. Deterministic State Manager",
        "FSM Workflows (Hardware & Software)\nSessionState.slots (extra='forbid')",
        face="#eff6ff",
        edge="#1d4ed8",
        badge="PLANNER",
    )

    # Component 3: LLM Generator (Top-Right)
    draw_box(
        70.5,
        41.5,
        25.0,
        10.0,
        "3. Local LLM Generator",
        "Qwen2.5-1.5B/3B-Instruct (CPU/GPU)\nGrounded QA + Query Rewriting",
        face="#f5f3ff",
        edge="#7c3aed",
        badge="GENERATIVE",
    )

    # Component 5: Bounded Session Memory (Mid-Left, explicitly isolated)
    draw_box(
        4.5,
        26.5,
        24.0,
        10.0,
        "5. Bounded Session Memory",
        "window_k=3 + Rolling Summary (<=120w)\nISOLATED from SessionState.slots",
        face="#fefce8",
        edge="#ca8a04",
        badge="ISOLATED",
    )

    # Component 4: Hybrid Retrieval Store (Mid-Center)
    draw_box(
        35.5,
        26.5,
        27.0,
        10.0,
        "4. Hybrid Retrieval Store (RAG)",
        "BM25Okapi + all-MiniLM-L6-v2 NumPy\nRRF (k=60) | <untrusted_kb_context>",
        face="#ecfdf5",
        edge="#059669",
        badge="WORKER",
    )

    # Component 6: Validated Tool Interface (Mid-Right)
    draw_box(
        70.5,
        26.5,
        25.0,
        10.0,
        "6. Validated Tool Interface",
        "4 Pydantic Local Tools + 2-Step Chain\nlookup -> eligibility -> create_it_ticket",
        face="#ecfdf5",
        edge="#047857",
        badge="WORKER",
    )

    # Component 7: Safety / Confirmation Gate (Bottom-Left/Center)
    draw_box(
        10.0,
        13.0,
        36.0,
        9.2,
        "7. Safety, Citation & Confirmation Gate",
        "Pydantic/Regex Slot Gate | One-Time confirmation_token\nidempotency_key | Citation Audit | DOC11 Injection Sandbox",
        face="#fef2f2",
        edge="#dc2626",
        badge="VERIFIER",
    )

    # Component 8: Recovery Path (Bottom-Right)
    draw_box(
        54.0,
        13.0,
        36.0,
        9.2,
        "8. Bounded Recovery & Escalation Path",
        "Capped Retries (max_retries=2) | Pre-LLM Abstention Gate\nSlot-Rejection Reprompt | ESCALATED / CANCELLED",
        face="#fff7ed",
        edge="#ea580c",
        badge="VERIFIER",
    )

    # Bottom Data Layer (outside Unified Engine)
    draw_box(
        6.0,
        1.5,
        40.0,
        7.0,
        "Curated Policy KB (data/corpus/)",
        "DOC01–DOC10 Policies (39 Chunks) + DOC11 Injection Fixture",
        face="#f1f5f9",
        edge="#475569",
    )
    draw_box(
        54.0,
        1.5,
        40.0,
        7.0,
        "Local SQLite Store (data/structured/it_helpdesk.db)",
        "employees (15) | assets (25) | software_catalog (12) | service_tickets | audit_log",
        face="#f1f5f9",
        edge="#475569",
    )

    # Core Routing & Dataflow Arrows
    draw_arrow((28.5, 46.5), (35.5, 46.5), "intent + slots", "#1d4ed8", label_offset=(0, 1.3))
    draw_arrow((62.5, 46.5), (70.5, 46.5), "NLU / synth", "#7c3aed", label_offset=(0, 1.3))
    draw_arrow((28.5, 31.5), (35.5, 31.5), "MemorySnapshot\n(rewrite)", "#ca8a04", label_offset=(0, 2.0))
    draw_arrow((49.0, 41.5), (49.0, 36.5), "policy QA\n(no slot edit)", "#059669", label_offset=(7.2, 0))
    draw_arrow((62.5, 43.0), (70.5, 34.0), "verified slots", "#047857", rad=-0.12, label_offset=(2.5, 1.5))
    draw_arrow((62.5, 32.5), (70.5, 43.5), "sandbxd ctx", "#7c3aed", rad=0.12, label_offset=(-1.5, 1.2))

    # Verifier & Recovery Arrows
    draw_arrow((42.0, 26.5), (35.0, 22.2), "cite/sandbox", "#dc2626", label_offset=(-4.5, 0.3))
    draw_arrow((76.0, 26.5), (46.0, 20.0), "token + idemp", "#dc2626", rad=0.08, label_offset=(2.0, -1.3))
    draw_arrow((46.0, 17.6), (54.0, 17.6), "fail / abstain", "#ea580c", label_offset=(0, 1.2))
    draw_arrow((84.0, 26.5), (80.0, 22.2), "DB retry<=2", "#ea580c", label_offset=(5.2, 0.2))

    # Strict Isolation Divider Annotation
    ax.text(
        16.5,
        38.8,
        "✕ NO slot mutation across boundary",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#b91c1c",
    )

    # Storage Arrows
    draw_arrow((30.0, 8.5), (45.0, 26.5), "BM25 + Dense", "#475569", rad=-0.1, style="--", label_offset=(-5.5, -2.0))
    draw_arrow((78.0, 26.5), (78.0, 8.5), "SQLite R/W +\naudit_log", "#475569", style="--", label_offset=(7.5, -1.0))

    fig.tight_layout(pad=0.3)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


if __name__ == "__main__":
    out = generate_architecture_diagram()
    print(f"Generated 8-component architecture diagram: {out} ({out.stat().st_size} bytes)")
