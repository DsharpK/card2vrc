"""The page a user reads after a conversion: what was made, what to check, how to change it."""
from __future__ import annotations

import html
import json
from pathlib import Path

STYLE = """
body{font-family:'Malgun Gothic','Segoe UI',sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#222;background:#fafafa;line-height:1.55}
h1{font-size:22px} h2{font-size:18px;margin-top:32px;border-bottom:1px solid #ccc;padding-bottom:4px} h3{font-size:15px}
table{border-collapse:collapse;font-size:13px;margin:8px 0} td,th{border:1px solid #ccc;padding:3px 8px;text-align:left}
th{background:#eee} .warn{background:#fff3cd;border:1px solid #e0c060;padding:8px 12px;margin:8px 0}
.shots img{height:360px;margin-right:6px;border:1px solid #ccc;background:#666} code{background:#eee;padding:1px 4px}
.num{text-align:right} .bad{color:#b00020;font-weight:bold} .minor{color:#a15c00}
.poses td,.poses th{padding:2px 5px;font-size:12px;white-space:nowrap}
"""
e = html.escape
KIND = {"clothes": "의상", "hair": "헤어", "accessory": "장식"}


def write(folder: Path, card, bundle, profile, entries, fitted_outfits, result, missing, overrides, seconds,
          shrink: dict | None = None, swayed: dict | None = None) -> Path:
    e = html.escape
    built = {b["name"]: b for b in result.get("outfits", [])}
    parts = [f"<h1>{e(card.display_name)} → {e(profile.config['name'])}</h1>",
             f"<p>패키지: <code>{e(Path(result['output']).name)}</code> · 변환 시간 {seconds:.0f}초 · 코디 {len(entries)}개</p>",
             "<h2>사용 방법</h2><ol>"
             "<li>Unity에서 아바타 프로젝트를 열고 <b>Assets → Import Package → Custom Package</b>로 위 패키지를 임포트합니다.</li>"
             f"<li><code>{e(result.get('outfits', [{}])[0].get('prefab', ''))}</code> 같은 코디 프리팹을 Hierarchy의 아바타 루트"
             f"(<code>{e(profile.config['avatar_root'])}</code>) 위에 끌어다 놓습니다.</li>"
             "<li>끝입니다. 업로드(또는 Play) 때 Modular Avatar가 본을 합치고, 메뉴에 파츠별 스위치가 생깁니다.</li></ol>"
             "<p>결과를 바꾸고 싶으면 이 폴더의 <code>overrides.json</code>을 고친 뒤 같은 카드로 다시 실행하세요. "
             "게임은 다시 뜨지 않고 몇 분 안에 끝납니다. 같은 경로로 다시 임포트하면 기존 것이 교체됩니다.</p>"]
    warnings = list(result.get("warnings", []))
    if missing:
        parts.append("<h2>게임에 설치되지 않은 모드</h2><div class='warn'>아래 모드가 쓰인 파츠는 게임에서도 보이지 않으므로 결과에 없습니다.<ul>"
                     + "".join(f"<li>{e(m.describe())}</li>" for m in missing) + "</ul></div>")
    if warnings:
        parts.append("<h2>경고</h2><div class='warn'><ul>" + "".join(f"<li>{e(w)}</li>" for w in warnings) + "</ul></div>")
    for entry, fitted in zip(entries, fitted_outfits):
        info = built.get(entry["name"], {})
        recipe = json.loads((Path(entry["recipe"]) / "recipe.json").read_text(encoding="utf-8"))
        group_of = {mesh: group["label"] for group in recipe["groups"] for mesh in group["meshes"]}
        parts.append(f"<h2>코디 {entry['index']} — {e(entry['name'])}</h2>")
        parts.append(f"<p>정점 {info.get('vertices', 0):,} · 삼각형 {info.get('triangles', 0):,} · 흔들림(PhysBone) {info.get('physbones', 0)}개 · "
                     f"충돌체 {info.get('colliders', 0)}개 · 메뉴 스위치 {info.get('toggles', 0)}개(동기화 파라미터 {info.get('toggles', 0)}비트)</p>")
        shots = [p for p in sorted((folder / "preview" / f"{entry['index']:02d}").glob("*.png"))]
        if shots:
            parts.append("<div class='shots'>" + "".join(f"<img src='{e(p.relative_to(folder).as_posix())}'>" for p in shots) + "</div>"
                         "<p>회색은 아바타 몸입니다. 색과 그림자는 Unity에서 lilToon으로 보이는 것과 다릅니다(형태 확인용).</p>")
        rows = []
        for mesh in fitted.meshes:
            before, after = mesh.stats.get("under_skin_before"), mesh.stats.get("under_skin_after")
            under = "" if before is None else f"{before} → <span class='{'bad' if after and after > 20 else ''}'>{after}</span>"
            rows.append(f"<tr><td>{e(mesh.name)}</td><td>{KIND.get(mesh.kind, mesh.kind)}</td><td>{e(group_of.get(mesh.name, ''))}</td>"
                        f"<td class='num'>{mesh.stats.get('vertices', 0):,}</td><td class='num'>{under}</td>"
                        f"<td>{'고정형' if mesh.rigid else ''}</td></tr>")
        parts.append("<table><tr><th>파츠</th><th>종류</th><th>메뉴 스위치</th><th>정점</th><th>피부 밑 정점(전 → 후)</th><th></th></tr>"
                     + "".join(rows) + "</table>")
        parts.append(_feet(entry.get("foot") or {}))
        parts.append(_pose_check(recipe, entry["index"], shrink or {}))
        replaced = sorted({path for group in recipe["groups"] for path in group["hide_avatar"]})
        if replaced:
            parts.append("<p>이 코디의 헤어·귀·꼬리 스위치가 켜져 있는 동안 아바타의 다음 오브젝트는 꺼집니다: "
                         + ", ".join(f"<code>{e(p)}</code>" for p in replaced) + "</p>")
    from . import sway as sway_module
    parts.append(sway_module.report_html(swayed, (swayed or {}).get("picture")))
    parts.append("<h2>overrides.json 항목</h2><table>"
                 "<tr><th>항목</th><th>뜻</th></tr>"
                 "<tr><td>outfits</td><td>변환할 코디 번호 목록. null이면 전부.</td></tr>"
                 "<tr><td>look</td><td>avatar: 그림자색을 아바타의 lilToon 설정에 맞춤. game: 게임에서 구운 그림자 텍스처를 사용.</td></tr>"
                 "<tr><td>texture_max</td><td>텍스처 최대 크기(픽셀).</td></tr>"
                 "<tr><td>margin_mm</td><td>옷을 피부에서 띄우는 거리. 피부가 비치면 늘립니다.</td></tr>"
                 "<tr><td>heel</td><td>auto: 신발이 있으면 평발 상태에 맞추고, 굽 있는 신발로 감지되면 그 기울기에 가장 가까운 발 상태에 맞춤. flat / low / high: 그 상태로 고정. keep: 아바타 발을 건드리지 않음. 코디별 지정 가능.</td></tr>"
                 "<tr><td>floor</td><td>auto: 신발 밑창이 지면에 닿도록 MA Floor Adjuster를 프리팹에 넣음. off: 넣지 않음.</td></tr>"
                 "<tr><td>pose_check</td><td>true면 관절을 굽혀 가며 관통을 검사하고, 고칠 수 있는 곳은 옷을 밀어냅니다.</td></tr>"
                 "<tr><td>sway_check</td><td>true면 빌드한 프리팹을 PhysBone으로 실제 재생해 흔들림을 검사하고, 걸린 줄을 고쳐 다시 빌드합니다(1~2분 추가).</td></tr>"
                 "<tr><td>shrink</td><td>자세 검증 뒤에도 피부가 나오는 곳에 소체 Shrink 키를 쓸지. ask: 매번 물어봄, yes: 항상 사용, no: 사용 안 함.</td></tr>"
                 "<tr><td>skip_meshes</td><td>빼고 싶은 파츠 이름 목록(위 표의 파츠 이름).</td></tr>"
                 "<tr><td>kinds</td><td>파츠 종류를 직접 지정. 예: {\"o_mimi_fox\": \"accessory\"}</td></tr>"
                 "<tr><td>sway</td><td>흔들림 값. 예: {\"head\": {\"pull\": 0.2, \"spring\": 0.3}, \"skirt\": {\"limit_angle\": 50}}. "
                 "키는 head·torso·skirt·limb 또는 본 이름.</td></tr></table>")
    parts.append(f"<p style='color:#777;font-size:12px'>현재 overrides: <code>{e(json.dumps({k: v for k, v in overrides.items() if not k.startswith('_')}, ensure_ascii=False))}</code></p>")
    page = f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{e(card.display_name)} — kk2vrc</title><style>{STYLE}</style></head><body>{''.join(parts)}</body></html>"
    path = folder / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


GRADE_CLASS = {"ok": "", "minor": "minor", "bad": "bad"}


def _feet(foot: dict) -> str:
    """How the avatar's foot is shaped under this outfit, and where its shoes stand."""
    states = foot.get("states") or {}
    if not states:
        return ""
    from .heel import LABELS
    shoes, state = foot.get("shoes"), foot.get("state")
    table = "".join(f"<tr><td>{'▶ ' if name == state else ''}{e(LABELS.get(name, name))} ({e(name)})</td><td>{entry['angle']:.0f}°</td>"
                    f"<td>{e(', '.join(f'{k} = {v:g}' for k, v in entry['shapes'].items()) or '아바타 그대로 (키 없음)')}</td></tr>"
                    for name, entry in states.items())
    lines = ["<h4>발 모양 (힐 키)</h4>"]
    if shoes:
        lines.append(f"<p>게임 신발 <code>{e(shoes['mesh'])}</code>: 발바닥 기울기 {shoes['foot_angle']:.0f}°, 밑창 두께 뒤꿈치 {shoes['heel_mm']:.0f} mm / "
                     f"앞꿈치 {shoes['ball_mm']:.0f} mm → 발바닥이 {shoes['angle']:.0f}° 기울도록 만들어진 신발"
                     f"{' (굽 있는 신발로 감지)' if foot.get('raised') and foot.get('wanted') == 'auto' else ''}.</p>")
    else:
        lines.append("<p>이 코디에는 신발이 없습니다.</p>")
    if state is None:
        lines.append("<p><b>아바타의 발 모양은 건드리지 않았습니다.</b></p>")
    else:
        asked = "" if foot.get("wanted") == "auto" else " (overrides.json에서 지정)"
        shapes = states[state]["shapes"]
        lines.append(f"<p><b>{e(LABELS.get(state, state))}</b> 상태의 발에 맞춰 피팅했습니다{asked}. " +
                     (f"발에 닿는 파츠(신발·양말)의 스위치가 켜져 있는 동안 MA Shape Changer가 소체의 "
                      f"<code>{e(', '.join(f'{k} = {v:g}' for k, v in shapes.items()))}</code> 을 켭니다."
                      if shapes else "이 상태는 아바타의 원래 발 모양이라 키를 건드리지 않습니다.") + "</p>")
    lines.append(f"<table class='poses'><tr><th>아바타 발 상태</th><th>발바닥 기울기</th><th>블렌드셰이프</th></tr>{table}</table>")
    ground = foot.get("floor")
    if ground:
        gap = ground["y"] * 1000
        where = "지면에 닿아 있습니다" if abs(gap) < 3 else (f"지면에서 {gap:.0f} mm 떠 있습니다" if gap > 0 else f"지면 아래로 {-gap:.0f} mm 내려가 있습니다")
        lines.append(f"<p>신발 밑창은 아바타 원점 기준으로 {where}. " +
                     ("프리팹 안의 <code>Floor (shoe soles)</code> 오브젝트(MA Floor Adjuster)가 업로드 때 아바타 높이를 그만큼 옮겨 밑창이 지면에 닿게 합니다. "
                      "아바타에 Floor Adjuster가 이미 있거나 코디 프리팹을 여러 개 올리면 하나만 켜 두세요."
                      if foot.get("adjust_floor") else "높이 보정은 넣지 않았습니다.") + "</p>")
    lines.append("<p class='minor'>바꾸려면 overrides.json의 <code>heel</code>을 auto / flat / low / high / keep 중 하나로 "
                 "(코디별로는 {\"0\": \"high\", \"default\": \"auto\"}), <code>floor</code>를 auto / off 로 적고 다시 실행하세요.</p>")
    return "\n".join(lines)


def _pose_check(recipe: dict, outfit: int, shrink: dict) -> str:
    """The pose check of one outfit as a table: pieces down, poses across."""
    checked = recipe.get("pose_check")
    if not checked:
        return "<p>자세 검증을 하지 않았습니다(overrides.json의 pose_check).</p>"
    poses = checked["poses"]
    out = ["<h3>자세 검증</h3><p>아바타와 옷을 같은 웨이트로 굽혀 보고, 옷에 가려져 있던 피부가 옷 밖으로 나온 곳을 셉니다. "
           "칸은 <b>나온 정점 수 · 가장 깊은 곳(mm)</b>, 빈칸은 그 자세가 그 파츠를 움직이지 않는다는 뜻입니다. "
           "밀착 오차는 몸에 붙는 옷이 관절을 굽힐 때 피부와의 간격이 얼마나 변하는지입니다(장갑이 손가락을 따라가면 작습니다).</p>"]
    head = "".join(f"<th>{e(p['label'])}</th>" for p in poses)
    rows = []
    for name in sorted(checked["worst"]):
        cells, follow = [], (0.0, "")
        for pose in poses:
            entry = pose["meshes"].get(name)
            if entry is None:
                cells.append("<td></td>")
                continue
            text = "✓" if not entry["through"] else f"{entry['through']} · {entry['depth_mm']:.0f}"
            cells.append(f"<td class='num {GRADE_CLASS[entry['grade']]}'>{text}</td>")
            if entry.get("follow_mm", 0.0) > follow[0]:
                follow = (entry["follow_mm"], pose["label"])
        worst = checked["worst"][name]
        verdict = {"ok": "양호", "minor": "경미", "bad": "<span class='bad'>관통</span>"}[worst["grade"]]
        moved = checked.get("repaired", {}).get(name)
        note = f"{follow[0]:.0f} ({e(follow[1])})" if follow[1] else ""
        touch = checked.get("touching", {}).get(name, {})
        still = "✓" if not touch.get("above") else f"{touch['above']} · {touch['highest_mm']:.1f}"
        rows.append(f"<tr><td>{e(name)}</td><td>{verdict}</td><td class='num {'minor' if touch.get('above', 0) >= 3 else ''}'>{still}</td>"
                    f"{''.join(cells)}<td class='num'>{note}</td>"
                    f"<td class='num'>{'' if moved is None else f'{moved:.0f}'}</td></tr>")
    out.append("<p><b>서 있을 때 닿음</b>은 더 엄격한 검사입니다: 기본 자세에서 옷의 그려지는 부분 바로 밑 피부가 옷 면보다 조금이라도 위에 있는 지점 수와 "
               "가장 높은 곳(mm)을, 소체의 정점뿐 아니라 면 가운데까지 봅니다. 다른 옷이나 신발 안쪽에 가려진 곳은 세지 않습니다. "
               "양말의 발가락 사이처럼 구조상 남는 곳이 있습니다(신발을 신으면 보이지 않습니다).</p>")
    out.append(f"<div style='overflow-x:auto'><table class='poses'><tr><th>파츠</th><th>판정</th><th>서 있을 때 닿음</th>{head}<th>밀착 오차 mm</th><th>보정 이동 mm</th></tr>"
               + "".join(rows) + "</table></div>")
    mine = [p for p in shrink.get("proposals", []) if p["outfit"] == outfit]
    if mine:
        listed = ", ".join(f"{e(p['label'])} → {e(p['shape'])}" for p in mine)
        if shrink.get("used"):
            out.append(f"<p><b>소체 Shrink 키 사용함(최후의 수단)</b>: 해당 스위치가 켜진 동안만 적용됩니다 — {listed}</p>")
        else:
            out.append(f"<div class='warn'>남은 관통 중 소체 Shrink 키로 숨길 수 있는 곳: {listed}. 이번에는 <b>사용하지 않았습니다</b>. "
                       "쓰려면 변환할 때 나오는 질문에 '예'를 고르거나 overrides.json의 shrink를 yes로 바꾸세요.</div>")
    return "".join(out)
