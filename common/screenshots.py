"""Screenshot the executed notebook cells that display each chart.

Reads the saved notebooks (code, In [N] number and stored output) without running or
changing them, and writes PNGs to <task>/visuals/screenshots/.
Needs Playwright with Google Chrome or Chromium:  playwright install chromium
"""
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SCALE_FACTOR = 3          # device pixels per CSS pixel, for sharp text
# Charts saved with larger lettering are placed smaller in the PDF, so their code text is
# captured larger by the same factor. Both reports read this.
SHRINK = {"fig2_test_and_residuals": 0.8, "fig3_forecast": 0.8}
NOTEBOOKS = {
    "task-1-insight-report": ("insight_analysis.ipynb", [
        "fig1_monthly_by_year", "fig2_long_term", "fig3_hourly_profile",
        "fig4_counters_hourly", "fig5_west_share"]),
    "task-2-forecast-report": ("forecasting_analysis.ipynb", [
        "fig1_exploration", "fig2_test_and_residuals", "fig3_forecast"]),
}
CSS = """<style>
html,body{margin:0!important;padding:0!important;background:#fff!important;overflow:hidden}
#notebook,#notebook-container,.container{width:WIDTHpx!important;margin:0!important;padding:0!important;
  box-shadow:none!important;min-height:0!important}
div.cell{padding:0!important;margin:0!important;border:0!important}
div.prompt{min-width:52px!important;width:52px!important;padding:3px 3px 3px 0!important}
div.output_prompt,div.out_prompt_overlay{display:none!important}
.prompt,.CodeMirror pre,.highlight pre,div.input_area pre{font-size:FONTpx!important;line-height:1.35!important}
div.input_area pre{padding:3px 5px!important;white-space:pre-wrap!important;word-break:break-word}
div.output_area,div.output_subarea{padding:0!important;max-width:none!important;display:block!important}
div.output_png img{width:IMAGEpx!important;max-width:none!important;height:auto!important}
a.anchor-link{display:none}
</style>"""


def cell_for(notebook, figure):
    for cell in notebook.cells:
        if cell.cell_type == "code" and f'"{figure}.png"' in cell.source:
            if not any("image/png" in o.get("data", {}) for o in cell.outputs):
                raise RuntimeError(f"{figure}: run the notebook first, the cell has no saved image")
            return cell
    raise RuntimeError(f"no notebook cell displays {figure}.png")


def main():
    exporter = HTMLExporter(template_name="classic")
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(device_scale_factor=SCALE_FACTOR)
        page.route("http*://**", lambda route: route.abort())      # no web requests needed
        for task, (name, figures) in NOTEBOOKS.items():
            notebook = nbformat.read(ROOT / task / "notebooks" / name, as_version=4)
            out = ROOT / task / "visuals" / "screenshots"
            out.mkdir(parents=True, exist_ok=True)
            for figure in figures:
                with Image.open(ROOT / task / "visuals" / f"{figure}.png") as im:
                    inches = im.width / im.info["dpi"][0]
                width = round(inches * 96)            # 96 CSS px per inch of the original figure
                single = nbformat.v4.new_notebook(cells=[cell_for(notebook, figure)],
                                                  metadata=notebook.metadata)
                html, _ = exporter.from_notebook_node(single)
                css = CSS.replace("WIDTH", str(width)).replace("IMAGE", str(width))
                css = css.replace("FONT", f"{8.2 / SHRINK.get(figure, 1):.1f}")
                page.set_viewport_size({"width": width, "height": 1600})
                page.set_content(html.replace("</head>", css + "</head>"), wait_until="load")
                page.locator("#notebook-container").screenshot(path=out / f"{figure}.png")
                print(f"{task}/visuals/screenshots/{figure}.png")
        browser.close()


if __name__ == "__main__":
    main()
