"""
Build perfect, publication-quality HTML and PDF for the Project Report.
Uses robust string replacements for clean rendering of formulas, figures, and styling.
"""

import os, base64, re, markdown, subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(BASE_DIR, "PROJECT_REPORT.md")
HTML_PATH = os.path.join(BASE_DIR, "PROJECT_REPORT.html")
PDF_PATH = os.path.join(BASE_DIR, "PROJECT_REPORT.pdf")
ASSETS_DIR = os.path.join(BASE_DIR, "report_assets")

def get_b64(fname):
    p = os.path.join(ASSETS_DIR, fname)
    if os.path.exists(p):
        with open(p, "rb") as f:
            return f"data:image/png;base64,{base64.b64encode(f.read()).decode()}"
    return ""

def build():
    with open(MD_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Base64 Figures Map
    fig_map = {
        "architecture_diagram": (get_b64("architecture_diagram.png"), "Figure 5.1: Multi-Layer Perceptron (MLP) Deep Architecture for Rainfall Classification"),
        "city_rainfall_distribution": (get_b64("city_rainfall_distribution.png"), "Figure 4.1: Rainfall Distribution (RainTomorrow) Across 8 Indian Meteorological Hubs"),
        "correlation_matrix": (get_b64("correlation_matrix.png"), "Figure 4.2: Pearson Correlation Matrix of Atmospheric Parameters"),
        "roc_curve": (get_b64("roc_curve.png"), "Figure 7.1: Receiver Operating Characteristic (ROC) Curve on Test Set (AUC = 0.9275)"),
        "confusion_matrix": (get_b64("confusion_matrix.png"), "Figure 7.2: Confusion Matrix Heatmap for Unseen Test Observations"),
        "loss_curve": (get_b64("loss_curve.png"), "Figure 7.3: Training and Validation BCE Loss Convergence Curves across Epochs"),
    }

    # Replace figure blocks (accounting for any leading spaces)
    for k, (b64, caption) in fig_map.items():
        pattern = rf'[ \t]*\[Figure.*?\].*?\(Image located at: report_assets/{k}\.png\)'
        replacement = f'\n\n<div class="figure-container"><img src="{b64}" class="report-img" /><p class="caption">{caption}</p></div>\n\n'
        text = re.sub(pattern, replacement, text, flags=re.DOTALL)

    # 2. Convert Flowchart
    flowchart_pattern = r'\[User Web Form\]\s*│\s*▼\s*\[Input Validation & Default Imputation\].*?\[Dynamic Streamlit Dashboard Rendering.*?\]'
    flowchart_html = """
<div class="pipeline-flow">
  <div class="flow-step"><b>1. User Weather Form:</b> Raw readings from 8 Indian cities entered via interactive UI</div>
  <div class="flow-arrow">&#8595;</div>
  <div class="flow-step"><b>2. Input Validation & Imputation:</b> Numerical bounds verified, median/mode imputation applied</div>
  <div class="flow-arrow">&#8595;</div>
  <div class="flow-step"><b>3. Domain Feature Engineering:</b> Diurnal Temp Range (Max - Min), Cyclical Wind Coordinates (sin &theta;, cos &theta;)</div>
  <div class="flow-arrow">&#8595;</div>
  <div class="flow-step"><b>4. Standardization & Encoding:</b> StandardScaler (&mu;=0, &sigma;=1) & LabelEncoder (0 to 7)</div>
  <div class="flow-arrow">&#8595;</div>
  <div class="flow-step"><b>5. PyTorch MLP Forward Pass:</b> Linear(17 &rarr; 64) &rarr; ReLU &rarr; Linear(64 &rarr; 32) &rarr; ReLU &rarr; Linear(32 &rarr; 1)</div>
  <div class="flow-arrow">&#8595;</div>
  <div class="flow-step"><b>6. Sigmoid Activation & Threshold Calibration:</b> <i>p</i> = &sigma;(z) &ge; 0.36 &rarr; Rain Likely</div>
  <div class="flow-arrow">&#8595;</div>
  <div class="flow-step"><b>7. Dashboard Output:</b> Instant result banner, confidence meter, and interactive probability donut gauge</div>
</div>
"""
    text = re.sub(flowchart_pattern, flowchart_html, text, flags=re.DOTALL)

    # 3. Mathematical Display Equations (Replacements)
    math_displays = [
        (
            r'\$\$\\hat\{y\} = f_\{\\theta\}\(\\mathbf\{x\}\) = \\sigma\\left\(\\mathbf\{W\}_3.*?\$\\$',
            '<div class="math-display"><i>ŷ</i> = <i>f</i><sub>θ</sub>(<b>x</b>) = σ( <b>W</b><sub>3</sub> · ReLU( <b>W</b><sub>2</sub> · ReLU( <b>W</b><sub>1</sub><b>x</b> + <b>b</b><sub>1</sub> ) + <b>b</b><sub>2</sub> ) + <i>b</i><sub>3</sub> )</div>'
        ),
        (
            r'\$\$\\hat\{Y\} = \\begin\{cases\}.*?\\end\{cases\}\$\$',
            '<div class="math-display"><i>Ŷ</i> = <b>Rain Likely</b> (1) &nbsp;if <i>ŷ</i> &ge; &tau;; &nbsp; else &nbsp; <b>No Rain</b> (0)</div>'
        ),
        (
            r'\$\$\\text\{RainToday\}_t = \\begin\{cases\}.*?\\end\{cases\}\$\$',
            '<div class="math-display">RainToday<sub>t</sub> = <b>1 (Yes)</b> &nbsp;if Rainfall<sub>t</sub> &ge; 1.0 mm; &nbsp; else &nbsp; <b>0 (No)</b></div>'
        ),
        (
            r'\$\$\\text\{RainTomorrow\}_\{c, t\} = \\text\{RainToday\}_\{c, t\+1\}\$\$',
            '<div class="math-display">RainTomorrow<sub>c, t</sub> = RainToday<sub>c, t+1</sub> &nbsp;&nbsp;(Next-day precipitation state)</div>'
        ),
        (
            r'\$\$\\text\{TempRange\} = \\text\{MaxTemp\} - \\text\{MinTemp\}\$\$',
            '<div class="math-display">TempRange = MaxTemp − MinTemp &nbsp;&nbsp;(Diurnal Thermal Range)</div>'
        ),
        (
            r'\$\$\\theta_\{.*?\} = \\theta_\{.*?\} \\times \\frac\{\\pi\}\{180\.0\}\$\$',
            '<div class="math-display">&theta;<sub>rad</sub> = &theta;<sub>deg</sub> &times; (&pi; / 180.0)</div>'
        ),
        (
            r'\$\$\\text\{WindDir\\_sin\} = \\sin\(\\theta_\{.*?\}\)\$\$',
            '<div class="math-display">WindDir_sin = sin(&theta;<sub>rad</sub>), &nbsp;&nbsp;&nbsp; WindDir_cos = cos(&theta;<sub>rad</sub>)</div>'
        ),
        (
            r'\$\$z = \\frac\{x - \\mu_\{.*?\}\}\{\\sigma_\{.*?\}\}\$\$',
            '<div class="math-display"><i>z</i> = <span class="fraction"><span class="top"><i>x</i> − &mu;<sub>train</sub></span><span class="bottom">&sigma;<sub>train</sub></span></span> &nbsp;&nbsp;(Standard Normalization: &mu;=0, &sigma;=1)</div>'
        ),
        (
            r'\$\$\\mathbf\{a\}\^\{\(0\)\} = \\mathbf\{x\} \\in \\mathbb\{R\}\^\{17\}\$\$',
            '<div class="math-display"><b>a</b><sup>(0)</sup> = <b>x</b> &isin; &#8477;<sup>17</sup></div>'
        ),
        (
            r'\$\$\\mathbf\{z\}\^\{\(1\)\} = \\mathbf\{W\}\^\{\(1\)\}.*?\\mathbb\{R\}\^\{64\}\$\$',
            '<div class="math-display"><b>z</b><sup>(1)</sup> = <b>W</b><sup>(1)</sup><b>a</b><sup>(0)</sup> + <b>b</b><sup>(1)</sup>, &nbsp;&nbsp;&nbsp; <b>a</b><sup>(1)</sup> = ReLU(<b>z</b><sup>(1)</sup>) &isin; &#8477;<sup>64</sup></div>'
        ),
        (
            r'\$\$\\mathbf\{z\}\^\{\(2\)\} = \\mathbf\{W\}\^\{\(2\)\}.*?\\mathbb\{R\}\^\{32\}\$\$',
            '<div class="math-display"><b>z</b><sup>(2)</sup> = <b>W</b><sup>(2)</sup><b>a</b><sup>(1)</sup> + <b>b</b><sup>(2)</sup>, &nbsp;&nbsp;&nbsp; <b>a</b><sup>(2)</sup> = ReLU(<b>z</b><sup>(2)</sup>) &isin; &#8477;<sup>32</sup></div>'
        ),
        (
            r'\$\$z\^\{\(3\)\} = \\mathbf\{W\}\^\{\(3\)\}.*?\\mathbb\{R\}\^\{1\}\$\$',
            '<div class="math-display"><i>z</i><sup>(3)</sup> = <b>W</b><sup>(3)</sup><b>a</b><sup>(2)</sup> + <i>b</i><sup>(3)</sup> &isin; &#8477;<sup>1</sup></div>'
        ),
        (
            r'\$\$\\hat\{y\} = \\sigma\\left\(z\^\{\(3\)\}\\right\) = \\frac\{1\}\{1 \+ e\^\{-z\^\{\(3\)\}\}\}\$\$',
            '<div class="math-display"><i>ŷ</i> = &sigma;(<i>z</i><sup>(3)</sup>) = <span class="fraction"><span class="top">1</span><span class="bottom">1 + <i>e</i><sup>−<i>z</i><sup>(3)</sup></sup></span></span> &nbsp;&isin; [0, 1]</div>'
        ),
        (
            r'\$\$W_\{ij\}\^\{\(l\)\} \\sim \\mathcal\{N\}.*?b_i\^\{\(l\)\} = 0\$\$',
            '<div class="math-display"><i>W<sub>ij</sub></i><sup>(<i>l</i>)</sup> ~ &#119977;(0, &radic;(2 / <i>n</i><sub>in</sub><sup>(<i>l</i>)</sup>)), &nbsp;&nbsp;&nbsp; <i>b<sub>i</sub></i><sup>(<i>l</i>)</sup> = 0 &nbsp;&nbsp;(Kaiming He Normal)</div>'
        ),
        (
            r'\$\$\\text\{ReLU\}\(z\) = \\max\(0, z\)\$\$',
            '<div class="math-display">ReLU(<i>z</i>) = max(0, <i>z</i>)</div>'
        ),
        (
            r'\$\$\\mathcal\{L\}\(\\theta\) = -\\frac\{1\}\{N\}.*?\$\$',
            '<div class="math-display">&#8466;(&theta;) = − <span class="fraction"><span class="top">1</span><span class="bottom"><i>N</i></span></span> &sum;<sub><i>i</i>=1</sub><sup><i>N</i></sup> [ <i>y<sub>i</sub></i> log &sigma;(<i>z<sub>i</sub></i>) + (1 − <i>y<sub>i</sub></i>) log (1 − &sigma;(<i>z<sub>i</sub></i>)) ]</div>'
        ),
        (
            r'\$\$\\mathcal\{L\}_i = \\max\(z_i, 0\).*?\$\$',
            '<div class="math-display">&#8466;<sub><i>i</i></sub> = max(<i>z<sub>i</sub></i>, 0) − <i>z<sub>i</sub>y<sub>i</sub></i> + log(1 + <i>e</i><sup>−|<i>z<sub>i</sub></i>|</sup>) &nbsp;&nbsp;(Numerically Stable Log-Sum-Exp)</div>'
        ),
        (
            r'\$\$m_t = \\beta_1 m_\{t-1\}.*?\$\$',
            '<div class="math-display"><i>m<sub>t</sub></i> = &beta;<sub>1</sub><i>m</i><sub><i>t</i>−1</sub> + (1 − &beta;<sub>1</sub>)<i>g<sub>t</sub></i>, &nbsp;&nbsp;&nbsp; <i>v<sub>t</sub></i> = &beta;<sub>2</sub><i>v</i><sub><i>t</i>−1</sub> + (1 − &beta;<sub>2</sub>)<i>g<sub>t</sub></i><sup>2</sup></div>'
        ),
        (
            r'\$\$\\hat\{m\}_t = \\frac\{m_t\}\{1 - \\beta_1\^t\}.*?\$\$',
            '<div class="math-display"><i>m̂<sub>t</sub></i> = <i>m<sub>t</sub></i> / (1 − &beta;<sub>1</sub><sup><i>t</i></sup>), &nbsp;&nbsp;&nbsp; <i>v̂<sub>t</sub></i> = <i>v<sub>t</sub></i> / (1 − &beta;<sub>2</sub><sup><i>t</i></sup>)</div>'
        ),
        (
            r'\$\$\\theta_t = \\theta_\{t-1\} - \\frac\{\\alpha\}\{\\sqrt\{\\hat\{v\}_t\} \+ \\epsilon\} \\hat\{m\}_t\$\$',
            '<div class="math-display">&theta;<sub><i>t</i></sub> = &theta;<sub><i>t</i>−1</sub> − <span class="fraction"><span class="top">&alpha;</span><span class="bottom">&radic;<i>v̂<sub>t</sub></i> + &epsilon;</span></span> <i>m̂<sub>t</sub></i> &nbsp;&nbsp;(Adam Parameter Update)</div>'
        ),
        (
            r'\$\$\\text\{Accuracy\} = \\frac\{TP \+ TN\}\{TP \+ TN \+ FP \+ FN\}\$\$',
            '<div class="math-display">Accuracy = <span class="fraction"><span class="top">TP + TN</span><span class="bottom">TP + TN + FP + FN</span></span></div>'
        ),
        (
            r'\$\$\\text\{Precision\} = \\frac\{TP\}\{TP \+ FP\}\$\$',
            '<div class="math-display">Precision = <span class="fraction"><span class="top">TP</span><span class="bottom">TP + FP</span></span></div>'
        ),
        (
            r'\$\$\\text\{Recall\} = \\frac\{TP\}\{TP \+ FN\}\$\$',
            '<div class="math-display">Recall = <span class="fraction"><span class="top">TP</span><span class="bottom">TP + FN</span></span></div>'
        ),
        (
            r'\$\$\\text\{F1-Score\} = 2 \\times \\frac\{\\text\{Precision\}.*?\$\$',
            '<div class="math-display">F1-Score = 2 &times; <span class="fraction"><span class="top">Precision &times; Recall</span><span class="bottom">Precision + Recall</span></span></div>'
        ),
        (
            r'\$\$\\mathbf\{C\} = \\begin\{bmatrix\}.*?\\end\{bmatrix\} = \\begin\{bmatrix\} 3,418 & 376 \\\\ 232 & 794 \\end\{bmatrix\}\$\$',
            '<div class="math-display">Confusion Matrix <b>C</b> = <span class="matrix-bracket">[</span><table class="inline-matrix"><tr><td>3,418 (TN)</td><td>376 (FP)</td></tr><tr><td>232 (FN)</td><td>794 (TP)</td></tr></table><span class="matrix-bracket">]</span></div>'
        ),
    ]

    for pat, rep in math_displays:
        text = re.sub(pat, f"\n\n{rep}\n\n", text, flags=re.DOTALL)

    # 4. Clean literal string replacements (using str.replace to avoid regex escape errors)
    str_reps = [
        ("$1920 \\times 1080$", "1920 × 1080"),
        ("$\\times$", "×"),
        ("$\\approx$", "≈"),
        ("$\\pm$", "±"),
        ("$\\in$", "∈"),
        ("$\\sim$", "~"),
        ("$\\theta$", "θ"),
        ("$\\pi$", "π"),
        ("$\\mu = 0, \\sigma = 1$", "μ = 0, σ = 1"),
        ("$\\mu = 0$", "μ = 0"),
        ("$\\sigma = 1$", "σ = 1"),
        ("$\\mu_{train}$", "μ<sub>train</sub>"),
        ("$\\sigma_{train}$", "σ<sub>train</sub>"),
        ("$\\tau = 0.36$", "τ = 0.36"),
        ("$\\tau = 0.35$", "τ = 0.35"),
        ("$\\tau = 0.50$", "τ = 0.50"),
        ("$\\tau$", "τ"),
        ("$\\lambda = 10^{-5}$", "λ = 10<sup>−5</sup>"),
        ("$\\lambda$", "λ"),
        ("$\\alpha = 0.001$", "α = 0.001"),
        ("$\\alpha$", "α"),
        ("$\\beta_1 = 0.9$", "β₁ = 0.9"),
        ("$\\beta_2 = 0.999$", "β₂ = 0.999"),
        ("$\\beta_1, \\beta_2$", "β₁, β₂"),
        ("$\\beta_1$", "β₁"),
        ("$\\beta_2$", "β₂"),
        ("$\\epsilon = 10^{-8}$", "ε = 10<sup>−8</sup>"),
        ("$\\epsilon$", "ε"),
        ("$\\sigma(z)$", "σ(z)"),
        ("$\\sigma$", "σ"),
        ("$\\mathcal{D}$", "𝒟"),
        ("$\\mathcal{D}_{train}$", "𝒟<sub>train</sub>"),
        ("$\\mathcal{D}_{val}$", "𝒟<sub>val</sub>"),
        ("$\\mathcal{D}_{test}$", "𝒟<sub>test</sub>"),
        ("$\\mathcal{L}$", "ℒ"),
        ("$\\mathcal{L}_{val}$", "ℒ<sub>val</sub>"),
        ("$\\mathcal{L}_{best}$", "ℒ<sub>best</sub>"),
        ("$\\mathcal{O}(N^2)$", "O(N²)"),
        ("$\\mathbb{R}^{d}$", "ℝ<sup>d</sup>"),
        ("$\\mathbb{R}^{17}$", "ℝ<sup>17</sup>"),
        ("$\\mathbb{R}^{64}$", "ℝ<sup>64</sup>"),
        ("$\\mathbb{R}^{32}$", "ℝ<sup>32</sup>"),
        ("$\\mathbb{R}^{1}$", "ℝ<sup>1</sup>"),
        ("$\\mathbf{x}$", "<b>x</b>"),
        ("$\\mathbf{W}$", "<b>W</b>"),
        ("$\\mathbf{b}$", "<b>b</b>"),
        ("$\\mathbf{W}_1$", "<b>W</b>₁"),
        ("$\\mathbf{b}_1$", "<b>b</b>₁"),
        ("$\\mathbf{W}_2$", "<b>W</b>₂"),
        ("$\\mathbf{b}_2$", "<b>b</b>₂"),
        ("$\\mathbf{W}_3$", "<b>W</b>₃"),
        ("$b_3$", "<i>b</i>₃"),
        ("$\\hat{y}$", "<i>ŷ</i>"),
        ("$\\hat{Y}$", "<i>Ŷ</i>"),
        ("$AUC = 0.9275$", "AUC = 0.9275"),
        ("$r = 0.68$", "r = 0.68"),
        ("$r = -0.71$", "r = −0.71"),
        ("$TP$", "TP"),
        ("$TN$", "TN"),
        ("$FP$", "FP"),
        ("$FN$", "FN"),
        ("$N$", "N"),
        ("$p = 8$", "p = 8"),
        ("$t+1$", "t + 1"),
        ("$t-7$", "t − 7"),
        ("$z > 0$", "z > 0"),
        ("$^\\circ\\text{C}$", "°C"),
        ("$^\\circ\\text{C}", "°C"),
        ("0^\\circ\\text{–}360^\\circ", "0° – 360°"),
        ("0^\\circ\\text{ to }360^\\circ", "0° to 360°"),
        ("0^\\circ", "0°"),
        ("90^\\circ", "90°"),
        ("180^\\circ", "180°"),
        ("270^\\circ", "270°"),
        ("359^\\circ", "359°"),
        ("360^\\circ", "360°"),
        ("1^\\circ", "1°"),
        ("3^\\circ\\text{C}", "3°C"),
        ("6^\\circ\\text{C}", "6°C"),
        ("12^\\circ\\text{C}", "12°C"),
        ("18^\\circ\\text{C}", "18°C"),
        ("20^\\circ\\text{C}", "20°C"),
        ("24^\\circ\\text{C}", "24°C"),
        ("25^\\circ\\text{C}", "25°C"),
        ("29^\\circ\\text{C}", "29°C"),
        ("30^\\circ\\text{C}", "30°C"),
        ("35^\\circ\\text{C}", "35°C"),
        ("42^\\circ\\text{C}", "42°C"),
        ("50^\\circ\\text{C}", "50°C"),
        ("52^\\circ\\text{C}", "52°C"),
        ("0.0\\text{ mm}", "0.0 mm"),
        ("35.0\\text{ mm}", "35.0 mm"),
        ("1012\\text{ hPa}", "1012 hPa"),
        ("1004\\text{ hPa}", "1004 hPa"),
        ("1015\\text{ hPa}", "1015 hPa"),
        ("1006\\text{ hPa}", "1006 hPa"),
        ("1020\\text{ hPa}", "1020 hPa"),
        ("1010\\text{ hPa}", "1010 hPa"),
        ("1008\\text{ hPa}", "1008 hPa"),
        ("1.0\\text{ hr}", "1.0 hr"),
        ("1.0\\text{ hrs}", "1.0 hrs"),
        ("1.5\\text{ hrs}", "1.5 hrs"),
        ("2\\text{ hrs}", "2 hrs"),
        ("8.5\\text{ hrs}", "8.5 hrs"),
        ("11\\text{ hrs}", "11 hrs"),
        ("12.0\\text{ hrs}", "12.0 hrs"),
        ("5\\%", "5%"),
        ("20\\%", "20%"),
        ("25\\%", "25%"),
        ("35\\%", "35%"),
        ("65\\%", "65%"),
        ("80\\%", "80%"),
        ("90\\%", "90%"),
        ("92\\%", "92%"),
        ("100\\%", "100%"),
        ("5\\text{ km}", "5 km"),
        ("10\\text{ km}", "10 km"),
        ("12\\text{ km/h}", "12 km/h"),
        ("18\\text{ km/h}", "18 km/h"),
        ("25\\text{ km/h}", "25 km/h"),
        ("10\\text{ km/h}", "10 km/h"),
        ("15\\text{ km/h}", "15 km/h"),
        ("45\\text{ km/h}", "45 km/h"),
        ("\\ge 1.0\\text{ mm}", "≥ 1.0 mm"),
        ("\\ge 1.0 mm", "≥ 1.0 mm"),
        ("\\ge 1 mm", "≥ 1.0 mm"),
        ("\\ge 0.36", "≥ 0.36"),
        ("\\ge 0.50", "≥ 0.50"),
        ("\\ge 0.35", "≥ 0.35"),
        ("\\ge 0.5", "≥ 0.5"),
        ("\\ge \\tau", "≥ τ"),
        ("< \\tau", "< τ"),
        ("< 1.0\\text{ mm}", "< 1.0 mm"),
        ("< 1.0 mm", "< 1.0 mm"),
        ("$\\ge 1.0\\text{ mm}$", "≥ 1.0 mm"),
        ("$\\ge 1.0 mm$", "≥ 1.0 mm"),
        ("$\\ge 1 mm$", "≥ 1.0 mm"),
        ("$\\ge 0.36$", "≥ 0.36"),
        ("$\\ge 0.50$", "≥ 0.50"),
        ("$\\ge 0.35$", "≥ 0.35"),
        ("$\\ge 0.5$", "≥ 0.5"),
        ("$\\ge \\tau$", "≥ τ"),
        ("$< \\tau$", "< τ"),
        ("$< 1.0\\text{ mm}$", "< 1.0 mm"),
        ("$< 1.0 mm$", "< 1.0 mm"),
        ("\\left(", "("),
        ("\\right)", ")"),
        ("\\text{mm}", "mm"),
        ("\\text{hPa}", "hPa"),
        ("\\text{km/h}", "km/h"),
        ("\\text{km}", "km"),
        ("\\text{hrs}", "hrs"),
        ("\\text{hr}", "hr"),
        ("\\ge", "≥"),
        ("\\le", "≤"),
        ("\\ne", "≠"),
    ]

    for old, new in str_reps:
        text = text.replace(old, new)

    # 5. Clean up remaining standalone dollars from single letter math
    text = re.sub(r'\$([a-zA-Z0-9_\-\+]+)\$', r'<i>\1</i>', text)
    text = text.replace("$", "")

    # 6. Page Breaks on Chapters and Major Sections
    text = text.replace('\\newpage', '\n\n<div class="page-break"></div>\n\n')
    for ch in range(1, 10):
        text = text.replace(f'# CHAPTER {ch}:', f'\n\n<div class="page-break"></div>\n\n# CHAPTER {ch}:')

    text = text.replace('# REFERENCES', '\n\n<div class="page-break"></div>\n\n# REFERENCES')
    text = text.replace('# APPENDIX A:', '\n\n<div class="page-break"></div>\n\n# APPENDIX A:')

    # 7. Convert Markdown to HTML
    html_body = markdown.markdown(text, extensions=['tables', 'fenced_code'])

    # 8. Complete HTML Envelope with Academic Typography & Printing Styles
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Rainfall Prediction Using Artificial Neural Networks (MLP) — Academic Project Report</title>
<style>
    @page {{
        size: A4 portrait;
        margin: 25mm 20mm 25mm 25mm;
        @bottom-center {{
            content: counter(page);
            font-family: 'Times New Roman', serif;
            font-size: 10pt;
            color: #333;
        }}
    }}
    
    body {{
        font-family: 'Times New Roman', Times, Georgia, serif;
        font-size: 12pt;
        line-height: 1.6;
        color: #111827;
        background: #ffffff;
        margin: 0;
        padding: 0;
        text-rendering: optimizeLegibility;
    }}
    
    /* Cover Page Styling */
    h1:first-of-type {{
        font-family: 'Arial', sans-serif;
        font-size: 19pt;
        font-weight: 800;
        text-align: center;
        line-height: 1.4;
        margin-top: 40px;
        margin-bottom: 25px;
        text-transform: uppercase;
        color: #0f172a;
        letter-spacing: 0.5px;
    }}
    
    /* Chapter Headers */
    h1:not(:first-of-type) {{
        font-family: 'Arial', sans-serif;
        font-size: 16pt;
        font-weight: 700;
        border-bottom: 2px solid #0f172a;
        padding-bottom: 6px;
        margin-top: 25px;
        margin-bottom: 18px;
        color: #0f172a;
        text-transform: uppercase;
        page-break-after: avoid;
    }}
    
    h2 {{
        font-family: 'Arial', sans-serif;
        font-size: 13pt;
        font-weight: 700;
        border-bottom: 1px solid #cbd5e1;
        padding-bottom: 3px;
        margin-top: 25px;
        margin-bottom: 12px;
        color: #1e293b;
        page-break-after: avoid;
    }}
    
    h3 {{
        font-family: 'Arial', sans-serif;
        font-size: 11.5pt;
        font-weight: 700;
        margin-top: 18px;
        margin-bottom: 8px;
        color: #334155;
        page-break-after: avoid;
    }}
    
    p {{
        text-align: justify;
        text-justify: inter-word;
        margin-top: 0;
        margin-bottom: 12px;
    }}
    
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        font-size: 10pt;
        page-break-inside: avoid;
    }}
    
    th, td {{
        border: 1px solid #94a3b8;
        padding: 7px 10px;
        text-align: left;
    }}
    
    th {{
        background-color: #f1f5f9;
        font-weight: 700;
        color: #0f172a;
    }}
    
    tr:nth-child(even) {{
        background-color: #f8fafc;
    }}
    
    pre {{
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 4px;
        padding: 10px 14px;
        font-size: 8.5pt;
        line-height: 1.4;
        overflow-x: hidden;
        white-space: pre-wrap;
        page-break-inside: avoid;
        margin: 16px 0;
    }}
    
    code {{
        font-family: 'Courier New', Courier, monospace;
        font-size: 9.5pt;
        background: #f1f5f9;
        padding: 1px 4px;
        border-radius: 3px;
    }}
    
    pre code {{
        background: none;
        padding: 0;
    }}
    
    .page-break {{
        page-break-before: always !important;
        break-before: page !important;
        clear: both;
        height: 0;
    }}
    
    hr {{
        border: none;
        border-top: 1px solid #e2e8f0;
        margin: 25px 0;
    }}
    
    .figure-container {{
        text-align: center;
        margin: 22px auto;
        page-break-inside: avoid;
    }}
    
    .report-img {{
        max-width: 90%;
        max-height: 380px;
        display: block;
        margin: 0 auto;
        border-radius: 4px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.15);
    }}
    
    .caption {{
        font-family: 'Arial', sans-serif;
        font-size: 9.5pt;
        font-weight: 700;
        color: #334155;
        margin-top: 8px;
        text-align: center;
    }}
    
    /* Math Display Box */
    .math-display {{
        text-align: center;
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 12pt;
        margin: 14px 0;
        padding: 9px 12px;
        background: #f8fafc;
        border-radius: 6px;
        border: 1px solid #e2e8f0;
        page-break-inside: avoid;
    }}
    
    .fraction {{
        display: inline-block;
        vertical-align: middle;
        text-align: center;
        padding: 0 4px;
        font-size: 10.5pt;
    }}
    
    .fraction .top {{
        display: block;
        border-bottom: 1.2px solid #111;
        padding-bottom: 2px;
    }}
    
    .fraction .bottom {{
        display: block;
        padding-top: 2px;
    }}
    
    /* Matrix Display */
    .inline-matrix {{
        display: inline-table;
        vertical-align: middle;
        border-collapse: collapse;
        margin: 0 2px;
    }}
    
    .inline-matrix td {{
        border: none;
        padding: 2px 8px;
        text-align: center;
        font-weight: 600;
    }}
    
    .matrix-bracket {{
        font-size: 22pt;
        font-weight: 300;
        vertical-align: middle;
    }}
    
    /* Flowchart Cards */
    .pipeline-flow {{
        margin: 20px auto;
        max-width: 650px;
        page-break-inside: avoid;
    }}
    
    .flow-step {{
        background: #f8fafc;
        border: 1.5px solid #0284c7;
        border-radius: 6px;
        padding: 8px 14px;
        font-size: 9.5pt;
        text-align: center;
        color: #0f172a;
    }}
    
    .flow-arrow {{
        text-align: center;
        font-size: 14pt;
        color: #0284c7;
        font-weight: 900;
        margin: 2px 0;
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(full_html)
    print("Clean HTML report generated at:", HTML_PATH)

    # 9. Compile with Brave Headless
    cmd = [
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print("Brave PDF generation completed.")

    # 10. Verify with pypdf
    import pypdf
    reader = pypdf.PdfReader(PDF_PATH)
    page_count = len(reader.pages)
    print(f"✅ Generated PDF has {page_count} pages.")

if __name__ == "__main__":
    build()
