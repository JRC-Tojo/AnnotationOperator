from copy import deepcopy
from pathlib import Path
import fitz  # PyMuPDF
import difflib
from typing import List, Dict, Tuple, Optional

def find_best_matching_block(old_text: str, new_blocks: List[Dict], threshold: float = 0.4) -> Tuple[Optional[Dict], float]:
    """新PDFの特定範囲のブロック群から、旧テキストと最も類似度が高いブロックを探索する"""
    best_ratio = 0.0
    best_block = None

    for new_block in new_blocks:
        # 空文字ブロックのスキップ
        if not new_block["text"]:
            continue
        ratio = difflib.SequenceMatcher(None, old_text, new_block["text"]).quick_ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_block = new_block

    if best_ratio >= threshold:
        return best_block, best_ratio
    return None, 0.0

def extract_changed_segments(old_text: str, new_text: str) -> List[str]:
    """
    旧テキストと新テキストを比較し、新テキスト側で『変更・追加』された具体的な文字列のリストを抽出する
    """
    if old_text == new_text:
        return []

    sm = difflib.SequenceMatcher(None, old_text, new_text)
    changed_segments = []

    # opcodes: (処理タグ, 旧開始, 旧終了, 新開始, 新終了)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        # 新ファイル側で文字が書き換わった(replace)、または追記された(insert)部分
        if tag in ('replace', 'insert'):
            segment = new_text[j1:j2].strip()
            # 1文字以上の意味のある変更のみを対象（改行やスペースのみの変更を除外）
            if segment and not segment.isspace():
                changed_segments.append(segment)
                
    return changed_segments

def auto_detect_and_annotate_diffs(old_pdf_path: Path, new_pdf_path: Path, output_pdf_path: Path, search_range: int = 5):
    """
    事前アノテーションなしで、旧PDFから新PDFへのテキスト変更箇所を自動検出し、
    新PDF側の変更された文言にアノテーション（赤枠）を付与する。
    """
    old_doc = fitz.open(old_pdf_path)
    new_doc = fitz.open(new_pdf_path)
    new_blocks_cache = {}

    def get_new_blocks_in_range(center_page: int) -> List[Dict]:
        start_page = max(0, center_page - search_range)
        end_page = min(len(new_doc) - 1, center_page + search_range)
        range_blocks = []
        for p in range(start_page, end_page + 1):
            if p not in new_blocks_cache:
                new_blocks_cache[p] = [
                    {"page_num": p, "rect": fitz.Rect(b[:4]), "text": b[4].strip()} 
                    for b in new_doc[p].get_text("blocks") if b[6] == 0
                ]
            range_blocks.extend([b.copy() for b in new_blocks_cache[p]])
        return range_blocks

    # 旧PDFの全ブロックを主軸にループを回す
    for page_num in range(len(old_doc)):
        old_page = old_doc[page_num]
        old_page_blocks = [
            {"rect": fitz.Rect(b[:4]), "text": b[4].strip()} 
            for b in old_page.get_text("blocks") if b[6] == 0
        ]

        for old_block in old_page_blocks:
            if not old_block["text"]:
                continue

            # 1. 周辺ページから最も文脈が近い（類似度の高い）新ブロックを探す
            target_new_blocks = get_new_blocks_in_range(page_num)
            new_anchor_block, sim_ratio = find_best_matching_block(old_block["text"], target_new_blocks)
            
            # 対応する新ブロックが見つかり、かつ完全に一致していない（変更の可能性がある）場合
            if new_anchor_block and sim_ratio < 1.0:
                
                # 2. ブロック内のどの文言が変更・追記されたかを文字レベルで抽出
                changed_texts = extract_changed_segments(old_block["text"], new_anchor_block["text"])
                input(changed_texts)
                
                if not changed_texts:
                    continue

                new_page = new_doc[new_anchor_block["page_num"]]
                
                # 3. 抽出された各変更文字列に対して、新ブロック内での正確な位置を割り出す
                for target_text in changed_texts:
                    # テキストがあまりに短い（1文字など）場合の誤検知を防ぐガード（必要に応じて調整）
                    if len(target_text) < 1:
                        continue
                        
                    # TODO: 探索対象のブロックに変更後の文字が複数存在する場合は、真に変更された場所でなくてもハイライト(下記例では``の文字)されてしまう
                    # ex) 変更文字 5 -> 4: 【基礎標準(H2`4`)】 解 6.`4`-5 より式 (`4`.2)による。
                    search_clip = fitz.Rect(new_anchor_block["rect"])
                    text_instances = new_page.search_for(target_text, clip=search_clip)
                    
                    if text_instances:
                        for text_instance in text_instances:
                            draw_rect = fitz.Rect(text_instance)
                                
                            # 安全対策（正規化と最小サイズ確保）
                            draw_rect.normalize()
                            if draw_rect.width < 1.0: draw_rect.x1 = draw_rect.x0 + 1.0
                            if draw_rect.height < 1.0: draw_rect.y1 = draw_rect.y0 + 1.0

                            # 新PDFの変更箇所に赤枠を追加
                            new_annot = new_page.add_rect_annot(draw_rect)
                            new_annot.set_colors(colors={"stroke": (1, 0, 0)})  # 変更箇所は赤枠
                            
                            info_text = f"【自動検出された変更】\n新テキストに更新・追記があります:\n「{target_text}」"
                            info_text = f"【更新あり】\n旧値: {old_block["text"]}\n新値: {target_text}"
                            new_annot.set_info(info={"title": "自動差分検出", "content": info_text})
                            new_annot.update()

    new_doc.save(output_pdf_path)
    old_doc.close()
    new_doc.close()
    print(f"自動差分チェックが完了しました。出力ファイル: {output_pdf_path}")

# --- スクリプトの実行テスト ---
if __name__ == "__main__":
    oldPath = Path(__file__).parent / 'oldSample.pdf'
    newPath = Path(__file__).parent / 'newSample.pdf'
    outputPath = Path(__file__).parent / 'auto_diff_annotated.pdf'
    
    if oldPath.exists() and newPath.exists():
        auto_detect_and_annotate_diffs(oldPath, newPath, outputPath)
    else:
        print("エラー: 比較対象のPDFファイルが配置されていません。")