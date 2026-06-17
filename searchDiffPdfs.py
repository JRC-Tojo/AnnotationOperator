from pathlib import Path
import fitz  # PyMuPDF
import difflib
import unicodedata
from typing import List, Tuple
from dataclasses import dataclass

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
    if category in ('Co', 'Cs'):  # 私用領域やサロゲートペアなどの文字化け対策
        return ""
        
    # 比較インデックスがズレるのを防ぐため、必ず1文字だけ返す
    return text[0]

def extract_document_chars(doc: fitz.Document) -> List[Token]:
    """
    ドキュメント全体から「1文字ずつ」正確な座標と共に抽出する。
    単語単位のズレをなくし、ピンポイントなアノテーションを可能にする。
    """
    tokens = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # rawdictを使用することで、1文字(char)単位の厳密な情報を取得
        data = page.get_text("rawdict")
        for block in data.get("blocks", []): # type: ignore
            if block.get("type") != 0:  # テキストブロック以外(画像等)はスキップ
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    for char_info in span.get("chars", []):
                        raw_char = char_info.get("c", "")
                        valid_char = get_valid_char(raw_char)
                        
                        if valid_char:
                            tokens.append(Token(
                                text=valid_char,
                                rect=fitz.Rect(char_info["bbox"]),
                                page_num=page_num
                            ))
    return tokens

def merge_tokens_into_rects(tokens: List[Token], max_char_gap: float = 8.0, max_line_gap: float = 4.0) -> List[Tuple[int, fitz.Rect, str]]:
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
        is_same_line = abs(token.rect.y0 - current_rect.y0) <= max_line_gap or abs(token.rect.y1 - current_rect.y1) <= max_line_gap
        # tokenがcurrent_rectの右側に隣接している、あるいは被っているか
        is_adjacent = (token.rect.x0 - current_rect.x1) <= max_char_gap
        
        if is_same_page and is_same_line and is_adjacent:
            # 矩形を合成（広げる）
            current_rect |= token.rect
            combined_text.append(token.text)
        else:
            # 離れた文字の場合は、一度現在の枠を保存して新しい枠を作り直す
            merged.append((current_page, fitz.Rect(current_rect), "".join(combined_text)))
            current_page = token.page_num
            current_rect = fitz.Rect(token.rect)
            combined_text = [token.text]
            
    merged.append((current_page, fitz.Rect(current_rect), "".join(combined_text)))
    return merged

def auto_detect_and_annotate_diffs(old_pdf_path: Path, new_pdf_path: Path, output_pdf_path: Path) -> None:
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
    # print(old_string, file=open('old_string.txt', 'w', encoding='utf-8'))
    # print(new_string, file=open('new_string.txt', 'w', encoding='utf-8'))
    sm = difflib.SequenceMatcher(None, old_string, new_string)
    
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
            
        elif tag in ('replace', 'insert'):
            # --- 【変更・追加】対象となる新PDF側の文字だけを取得 ---
            target_tokens = new_tokens[j1:j2]
            
            # 変更された文字同士が隣接している場合は枠を結合
            merged_items = merge_tokens_into_rects(target_tokens)
            
            # 旧値の取得
            old_val = "".join([t.text for t in old_tokens[i1:i2]]) if tag == 'replace' else ""
            
            for page_num, rect, text in merged_items:
                page = new_doc[page_num]
                
                # 安全対策
                draw_rect = fitz.Rect(rect)
                draw_rect.normalize()
                if draw_rect.width < 1.0: draw_rect.x1 = draw_rect.x0 + 1.0
                if draw_rect.height < 1.0: draw_rect.y1 = draw_rect.y0 + 1.0

                # 新しい変更箇所のみに赤枠を追加
                annot = page.add_rect_annot(draw_rect)
                
                # 色分け処理（赤：変更、緑：新規追加）
                if tag == 'replace':
                    annot.set_colors(colors={"stroke": (1, 0, 0)})  # 赤
                    info_text = f"【変更箇所】\n旧値: {old_val}\n新値: {text}"
                else:
                    annot.set_colors(colors={"stroke": (0, 1, 0)})  # 緑
                    info_text = f"【新規追加】\n追加された文言: {text}"
                    
                annot.set_info(info={"title": "自動差分検出", "content": info_text})
                annot.update()
                
        elif tag == 'delete':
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
    basePath = Path(__file__).parent / 'dist' / 'searchDiff'
    oldPath = basePath / 'oldSample2.pdf'
    newPath = basePath / 'newSample2.pdf'
    outputPath = basePath / 'search_diff_annotated2.pdf'
    
    if oldPath.exists() and newPath.exists():
        auto_detect_and_annotate_diffs(oldPath, newPath, outputPath)
        print(f"差分抽出が完了しました: {outputPath}")
    else:
        print("エラー: 比較対象のPDFファイルが配置されていません。")