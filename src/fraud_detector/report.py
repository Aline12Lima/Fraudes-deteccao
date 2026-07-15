"""Gera relatório Markdown e HTML a partir dos resultados da análise."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import markdown
from jinja2 import Environment, FileSystemLoader

from fraud_detector import __version__

TEMPLATES_DIR = Path(__file__).parent.parent.parent / "templates"


def _jinja_env() -> Environment:
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)))
    env.filters["format_int"] = lambda v: f"{int(v):,}".replace(",", ".")
    return env


def generate(
    dataset_path: str,
    dados: dict,
    metricas: dict,
    importancia: list[dict],
    exemplos_fraude: list[dict],
    modelo: str,
    reports_dir: str | Path = "reports",
    stem: str = "relatorio_fraude",
) -> tuple[Path, Path]:
    """
    Renderiza o relatório em Markdown e HTML.
    Retorna (caminho_md, caminho_html).
    """
    env = _jinja_env()
    template = env.get_template("report.md.j2")

    context = {
        "dataset_path": dataset_path,
        "data_analise": date.today().isoformat(),
        "modelo": modelo,
        "dados": dados,
        "metricas": metricas,
        "importancia": importancia,
        "exemplos_fraude": exemplos_fraude,
        "versao": __version__,
    }

    md_text = template.render(**context)

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    md_path = reports_dir / f"{stem}.md"
    html_path = reports_dir / f"{stem}.html"

    md_path.write_text(md_text, encoding="utf-8")

    html_body = markdown.markdown(md_text, extensions=["tables"])
    html_full = _wrap_html(html_body)
    html_path.write_text(html_full, encoding="utf-8")

    return md_path, html_path


def _wrap_html(body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Relatório de Detecção de Fraude</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         max-width: 900px; margin: 40px auto; padding: 0 20px; color: #222; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
  th {{ background: #f5f5f5; }}
  code {{ background: #f0f0f0; padding: 2px 5px; border-radius: 3px; }}
  blockquote {{ border-left: 4px solid #e63946; padding-left: 12px; color: #555; }}
  h1 {{ border-bottom: 2px solid #e63946; padding-bottom: 8px; }}
  h2 {{ border-bottom: 1px solid #eee; padding-bottom: 4px; }}
</style>
</head>
<body>
{body}
</body>
</html>"""
