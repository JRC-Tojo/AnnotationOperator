import difflib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import fitz  # PyMuPDF


@dataclass
class Token:
    """1文字ごとのテキストと座標情報を保持するデータクラス"""

    text: str
    rect: fitz.Rect
    page_num: int


def get_valid_char(text: str) -> str:
    """
    比較に有効な文字のみを抽出し、無効な記号や文字化けを切り捨てる正規化処理
    """
    if not text:
        return ""

    # PDF特有の未定義文字(cid:~)はノイズになるため除外
    if "cid:" in text:
        return ""

    # 改行やスペースなどの空白文字は比較から除外（文字の詰まりによる差分を防ぐため）
    if text.isspace() or not text.isprintable():
        return ""

    # 文字化けしてUnicodeの「私用領域 (Private Use Area)」などに割り当てられた記号を除外
    # ※正しい「φ」や「σ」は残りますが、PDF側のフォント問題で壊れているものはここで落とします
    category = unicodedata.category(text[0])
    if category in ("Co", "Cs"):  # 私用領域やサロゲートペアなどの文字化け対策
        return ""

    # 比較インデックスがズレるのを防ぐため、必ず1文字だけ返す
    return text[0]


def rect_distance(r1: fitz.Rect, r2: fitz.Rect) -> Tuple[float, float]:
    """
    2つの矩形（Rect）間の最短距離（境界線のギャップ）をX方向・Y方向別に計算する。
    中心位置の判定による誤作動を防ぐための重要ロジック。
    軸が重なっている場合は距離0.0となる。
    """
    # X方向の距離
    if r1.x1 < r2.x0:
        dx = r2.x0 - r1.x1
    elif r2.x1 < r1.x0:
        dx = r1.x0 - r2.x1
    else:
        dx = 0.0

    # Y方向の距離
    if r1.y1 < r2.y0:
        dy = r2.y0 - r1.y1
    elif r2.y1 < r1.y0:
        dy = r1.y0 - r2.y1
    else:
        dy = 0.0

    return dx, dy


def extract_document_chars(doc: fitz.Document) -> List[Token]:
    """
    文字単位から開始し、矩形の最短距離に基づいてボトムアップで
    行・ブロック（セル）を再帰的・段階的に構築する。
    """
    tokens = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        data = page.get_text("rawdict")

        # 1. ページ内の全文字を「最小単位のノード」としてベタで抽出
        raw_nodes = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    for char_info in span.get("chars", []):
                        raw_char = char_info.get("c", "")
                        valid_char = get_valid_char(raw_char)
                        if valid_char:
                            rect = fitz.Rect(char_info["bbox"])
                            raw_nodes.append(
                                {
                                    "rect": rect,
                                    "tokens": [
                                        Token(
                                            text=valid_char,
                                            rect=rect,
                                            page_num=page_num,
                                        )
                                    ],
                                }
                            )

        if not raw_nodes:
            continue

        # 2. 【フェーズ1】横方向の結合（文字を繋げて「行」にする）
        # 決定論的に美しく結合するため、まずは左上から並び替えて順次マージ
        while True:
            raw_nodes.sort(key=lambda n: (n["rect"].y0, n["rect"].x0))
            merged = False
            i = 0
            while i < len(raw_nodes) - 1:
                n1 = raw_nodes[i]
                n2 = raw_nodes[i + 1]
                r1, r2 = n1["rect"], n2["rect"]

                dx, dy = rect_distance(r1, r2)
                overlap_y = max(r1.y0, r1.y1) - min(r2.y0, r2.y1)
                min_h = min(r1.height, r2.height)

                # Y座標がほぼ同じ（重なり30%以上）かつ、横の隙間が文字幅以下(10px)なら結合
                # TODO: 数式などで用いられる添え字や注釈文字が隣接しているにもかかわらず判定されていない
                # --> dxの制限を撤廃すると隣接判定となるが、この問題について検討が必要
                if min_h > 0 and (overlap_y / min_h > 0.3) and dx <= 10:
                    n1["rect"] |= r2
                    n1["tokens"].extend(n2["tokens"])
                    # 添え字などの大小関係がある文字が結合すると、高さ基準で結合位置が決まる
                    # --> 文字順序（x方向）の左右が反転することがあるため、ソートをかける
                    n1["tokens"].sort(key=lambda t: (t.rect.x0, t.rect.y0))
                    raw_nodes.pop(i + 1)
                    merged = True
                else:
                    i += 1
            if not merged:
                break

        # TODO: デバッグ後は削除
        for node in raw_nodes:
            annot = page.add_rect_annot(node["rect"])
            annot.set_colors(colors={"stroke": (0.3, 0.3, 0.3)})
            annot.set_info(
                info={
                    "title": "自動差分検出",
                    "content": "".join(map(lambda t: t.text, node["tokens"])),
                }
            )
            annot.update()

        # 3. 【フェーズ2】縦方向の結合（行を繋げて「セル・段落ブロック」にする）
        # すでに行単位になっているため、要素数が減り高速に処理可能
        while True:
            raw_nodes.sort(key=lambda n: (n["rect"].y0, n["rect"].x0))
            merged = False
            i = 0
            while i < len(raw_nodes):
                j = i + 1
                while j < len(raw_nodes):
                    r1 = raw_nodes[i]["rect"]
                    r2 = raw_nodes[j]["rect"]
                    dx, dy = rect_distance(r1, r2)

                    overlap_x = min(r1.x1, r2.x1) - max(r1.x0, r2.x0)
                    min_w = min(r1.width, r2.width)
                    chr_height = min(r1.height, r2.height)

                    # X方向の重なりが30%以上あり、縦の隙間が文字高さの半分以下、の場合に縦方向も結合する
                    if (
                        min_w > 0
                        and (overlap_x / min_w > 0.3)
                        and dy <= (chr_height * 0.5)
                    ):
                        raw_nodes[i]["rect"] |= r2
                        raw_nodes[i]["tokens"].extend(
                            r2_tokens := raw_nodes[j]["tokens"]
                        )
                        raw_nodes.pop(j)
                        merged = True
                    else:
                        j += 1
                i += 1
            if not merged:
                break

        # 4. 完成したブロック（セル）を「人間が読む順序（大まかな行→左から右）」に最終ソート
        # TODO: このソートが本当にうまくできているのか確認が必要
        raw_nodes.sort(key=lambda n: (round(n["rect"].y0 / 1), n["rect"].x0))

        # 5. 各ブロック内のトークンをソートし、正確なブロックID・行IDを付与
        for block in raw_nodes:
            if block["tokens"]:
                for t in block["tokens"]:
                    tokens.append(t)

    # TODO: デバッグ後は削除
    doc.save("debug.pdf")
    input("output")
    return tokens


def merge_tokens_into_rects(
    tokens: List[Token], max_char_gap: float = 8.0, max_line_gap: float = 4.0
) -> List[Tuple[int, fitz.Rect, str]]:
    """
    隣接する変更文字のRect(矩形)を結合し、見やすい1つの枠にまとめる。
    """
    if not tokens:
        return []

    merged = []
    current_page = tokens[0].page_num
    current_rect = fitz.Rect(tokens[0].rect)
    combined_text = [tokens[0].text]

    for token in tokens[1:]:
        is_same_page = token.page_num == current_page

        # Y座標が近く（同じ行内か）、X座標が近い（隣の文字か）を判定
        is_same_line = (
            abs(token.rect.y0 - current_rect.y0) <= max_line_gap
            or abs(token.rect.y1 - current_rect.y1) <= max_line_gap
        )
        # tokenがcurrent_rectの右側に隣接している、あるいは被っているか
        is_adjacent = (token.rect.x0 - current_rect.x1) <= max_char_gap

        if is_same_page and is_same_line and is_adjacent:
            # 矩形を合成（広げる）
            current_rect |= token.rect
            combined_text.append(token.text)
        else:
            # 離れた文字の場合は、一度現在の枠を保存して新しい枠を作り直す
            merged.append(
                (current_page, fitz.Rect(current_rect), "".join(combined_text))
            )
            current_page = token.page_num
            current_rect = fitz.Rect(token.rect)
            combined_text = [token.text]

    merged.append((current_page, fitz.Rect(current_rect), "".join(combined_text)))
    return merged


def auto_detect_and_annotate_diffs(
    old_pdf_path: Path, new_pdf_path: Path, output_pdf_path: Path
) -> None:
    old_doc = fitz.open(old_pdf_path)
    new_doc = fitz.open(new_pdf_path)

    # 1. 全ページから「1文字単位」で抽出
    old_tokens = extract_document_chars(old_doc)
    new_tokens = extract_document_chars(new_doc)

    # 2. 比較速度を最大化するため、抽出した文字リストを1つの長い文字列に結合
    # （difflibは文字列同士の比較であれば数万文字あっても数秒で処理可能）
    old_string = "".join([t.text for t in old_tokens])
    new_string = "".join([t.text for t in new_tokens])

    # 3. 全文ストリーム同士で差分を計算
    print(old_string, file=open("old_string.txt", "w", encoding="utf-8"))
    print(new_string, file=open("new_string.txt", "w", encoding="utf-8"))
    sm = difflib.SequenceMatcher(None, old_string, new_string)

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue

        elif tag in ("replace", "insert"):
            # --- 【変更・追加】対象となる新PDF側の文字だけを取得 ---
            target_tokens = new_tokens[j1:j2]

            # 変更された文字同士が隣接している場合は枠を結合
            merged_items = merge_tokens_into_rects(target_tokens)

            # 旧値の取得
            old_val = (
                "".join([t.text for t in old_tokens[i1:i2]]) if tag == "replace" else ""
            )

            for page_num, rect, text in merged_items:
                page = new_doc[page_num]

                # 安全対策
                draw_rect = fitz.Rect(rect)
                draw_rect.normalize()
                if draw_rect.width < 1.0:
                    draw_rect.x1 = draw_rect.x0 + 1.0
                if draw_rect.height < 1.0:
                    draw_rect.y1 = draw_rect.y0 + 1.0

                # 新しい変更箇所のみに赤枠を追加
                annot = page.add_rect_annot(draw_rect)

                # 色分け処理（赤：変更、緑：新規追加）
                if tag == "replace":
                    annot.set_colors(colors={"stroke": (1, 0, 0)})  # 赤
                    info_text = f"【変更箇所】\n旧値: {old_val}\n新値: {text}"
                else:
                    annot.set_colors(colors={"stroke": (0, 1, 0)})  # 緑
                    info_text = f"【新規追加】\n追加された文言: {text}"

                annot.set_info(info={"title": "自動差分検出", "content": info_text})
                annot.update()

        elif tag == "delete":
            deleted_val = "".join([t.text for t in old_tokens[i1:i2]])
            if not new_tokens:
                continue

            # 新PDFのどの位置にカーソル（縦線）を引くか計算する
            if j1 > 0:
                # 削除された位置の直前の文字の「右端」
                target_token = new_tokens[j1 - 1]
                x_pos = target_token.rect.x1 + 1.5
            else:
                # 文頭で削除された場合は最初の文字の「左端」
                target_token = new_tokens[0]
                x_pos = target_token.rect.x0 - 1.5

            page = new_doc[target_token.page_num]

            # カーソルのように表示するための縦線の始点と終点
            p1 = fitz.Point(x_pos, target_token.rect.y0)
            p2 = fitz.Point(x_pos, target_token.rect.y1)

            # 直線（Line Annot）を追加
            annot = page.add_line_annot(p1, p2)
            annot.set_colors(colors={"stroke": (0, 0, 1)})  # 青
            annot.set_border(width=3)  # やや太めの線に設定

            info_text = f"【削除箇所】\n以下の文言が削除されました:\n{deleted_val}"
            annot.set_info(info={"title": "自動差分検出: 削除", "content": info_text})
            annot.update()

    new_doc.save(output_pdf_path)
    old_doc.close()
    new_doc.close()


if __name__ == "__main__":
    basePath = Path(__file__).parent / "dist" / "searchDiff"
    oldPath = basePath / "oldSample2.pdf"
    newPath = basePath / "newSample2.pdf"
    outputPath = basePath / "search_diff_annotated2.pdf"

    if oldPath.exists() and newPath.exists():
        auto_detect_and_annotate_diffs(oldPath, newPath, outputPath)
        print(f"差分抽出が完了しました: {outputPath}")
    else:
        print("エラー: 比較対象のPDFファイルが配置されていません。")
