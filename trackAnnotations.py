# =====================================
# 
# 旧PDFファイルに付与されたアノテーション位置を新PDFで追跡するプログラム
# 
# アノテーション部分のテキスト変更や改行やコンテンツ追加によるページ変更などを考慮した追跡を実現する
# 
# =====================================


from copy import deepcopy
from pathlib import Path
import fitz  # PyMuPDF
import difflib
import math
from typing import List, Dict, Tuple, Optional

def get_anchor_block(annot_rect: fitz.Rect, page_blocks: List[Dict]) -> Optional[Dict]:
    """
    アノテーションに対応する大まかなテキストブロックを特定する。
    
    【判定優先度】
    1. アノテーションの中心点が「内部に含まれている」ブロック群の中から、最も中心間距離が近いものを探す。
    2. 中心点がどのブロックにも含まれていない場合、単純に最も中心間距離が近いブロックを探す（フォールバック）。
    """
    # 【副作用対策】呼び出し元の矩形を汚染しないようクローンを作成
    local_annot_rect = fitz.Rect(annot_rect)
    
    # アノテーションの中心点を計算
    annot_cx = (local_annot_rect.x0 + local_annot_rect.x1) / 2
    annot_cy = (local_annot_rect.y0 + local_annot_rect.y1) / 2
    annot_center = fitz.Point(annot_cx, annot_cy)

    # --- ステップ1: 中心点を「内包する」ブロックからの探索 ---
    inside_best_block = None
    min_inside_distance = float("inf")

    for block in page_blocks:
        b_rect = fitz.Rect(block["rect"])
        
        # アノテーションの中心点がブロックの矩形範囲内にあるか判定
        # (PyMuPDFの Rect.contains() メソッドを使用、または座標で直接判定)
        if b_rect.contains(annot_center):
            b_cx = (b_rect.x0 + b_rect.x1) / 2
            b_cy = (b_rect.y0 + b_rect.y1) / 2
            distance = math.sqrt((annot_cx - b_cx)**2 + (annot_cy - b_cy)**2)
            
            if distance < min_inside_distance:
                min_inside_distance = distance
                inside_best_block = block

    # 中心点を内包するブロックが見つかった場合は、それを即座に返す
    if inside_best_block:
        return inside_best_block


    # --- ステップ2: フォールバック（どのブロックも中心点を内包していない場合） ---
    fallback_best_block = None
    min_fallback_distance = float("inf")
    
    for block in page_blocks:
        b_rect = fitz.Rect(block["rect"])
        b_cx = (b_rect.x0 + b_rect.x1) / 2
        b_cy = (b_rect.y0 + b_rect.y1) / 2
        distance = math.sqrt((annot_cx - b_cx)**2 + (annot_cy - b_cy)**2)
        
        if distance < min_fallback_distance:
            min_fallback_distance = distance
            fallback_best_block = block

    # 誤検知を防ぐため、あまりにも遠すぎる（200ピクセル以上）ブロックは除外
    if min_fallback_distance < 200:
        return fallback_best_block
        
    return None

def find_best_matching_block(old_text: str, new_blocks: List[Dict], threshold: float = 0.4) -> Tuple[Optional[Dict], float]:
    """新PDFの特定範囲のブロック群から、旧テキストと最も類似度が高いブロックを探索する"""
    best_ratio = 0.0
    best_block = None

    for new_block in new_blocks:
        ratio = difflib.SequenceMatcher(None, old_text, new_block["text"]).quick_ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_block = new_block

    if best_ratio >= threshold:
        return best_block, best_ratio
    return None, 0.0

def calculate_projected_rect(old_annot_rect: fitz.Rect, old_block_rect: fitz.Rect, new_block_rect: fitz.Rect) -> fitz.Rect:
    """旧ブロック内の相対座標を計算し、新ブロックのサイズに合わせて新座標を推定する（安全対策付き）"""
    w_old = max(old_block_rect.width, 1e-5)
    h_old = max(old_block_rect.height, 1e-5)

    # 旧ブロック内でのアノテーションの相対位置 (0.0 ~ 1.0)
    rel_x0 = (old_annot_rect.x0 - old_block_rect.x0) / w_old
    rel_y0 = (old_annot_rect.y0 - old_block_rect.y0) / h_old
    rel_x1 = (old_annot_rect.x1 - old_block_rect.x0) / w_old
    rel_y1 = (old_annot_rect.y1 - old_block_rect.y0) / h_old

    # 新ブロックのサイズに合わせて絶対座標に変換
    w_new = new_block_rect.width
    h_new = new_block_rect.height

    new_x0 = new_block_rect.x0 + rel_x0 * w_new
    new_y0 = new_block_rect.y0 + rel_y0 * h_new
    new_x1 = new_block_rect.x0 + rel_x1 * w_new
    new_y1 = new_block_rect.y0 + rel_y1 * h_new

    # 1. Rectオブジェクトを生成
    new_rect = fitz.Rect(new_x0, new_y0, new_x1, new_y1)
    
    # 2. 座標の逆転を修正（x0 > x1 などを自動で入れ替えて正しい矩形にする）
    new_rect.normalize()

    # 3. 直線や点など、幅や高さが「0」になりempty判定されるのを防ぐため、最低1ピクセルの厚みを強制的に持たせる
    if new_rect.width < 1.0:
        new_rect.x1 = new_rect.x0 + 1.0
    if new_rect.height < 1.0:
        new_rect.y1 = new_rect.y0 + 1.0

    return new_rect

def get_updated_text(old_block_text: str, new_block_text: str, old_annot_text: str) -> Tuple[str, bool]:
    """旧ブロック内の対象テキストが、新ブロック内でどう変化したかを文字レベルで追跡する"""
    # 完全一致で存在する場合は変更なし
    if old_annot_text in new_block_text and old_annot_text in old_block_text:
        return old_annot_text, False

    start_idx = old_block_text.find(old_annot_text)
    if start_idx == -1:
        # 万が一抽出できなかった場合のフォールバック（ブロック全体を返す）
        return new_block_text, True

    end_idx = start_idx + len(old_annot_text)
    sm = difflib.SequenceMatcher(None, old_block_text, new_block_text)

    new_chars = []
    # opcodes: (処理タグ, 旧開始, 旧終了, 新開始, 新終了)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        # アノテーション対象範囲と、差分ブロックの範囲の重なりを確認
        overlap_start = max(start_idx, i1)
        overlap_end = min(end_idx, i2)
        
        if overlap_start < overlap_end:
            if tag == 'equal':
                # 変化しなかった部分はそのまま取得
                offset = overlap_start - i1
                length = overlap_end - overlap_start
                new_chars.append(new_block_text[j1 + offset : j1 + offset + length])
            elif tag in ('replace', 'insert'):
                # 置換・挿入された場合は、対応する新テキストのチャンクを全て取得
                new_chars.append(new_block_text[j1:j2])

    new_val = "".join(new_chars).strip()
    return new_val if new_val else new_block_text, True

def track_and_transfer_annotations(old_pdf_path: Path, new_pdf_path: Path, output_pdf_path: Path, search_range: int = 5):
    """
    変更内容の追跡に特化したメイン処理
    
    @param: `old_pdf_path` - 旧PDFファイルのファイルパス
    @param: `new_pdf_path` - 新PDFファイルのファイルパス
    @param: `output_pdf_path` - 旧PDFのアノテーションに対応する新PDFファイルの位置にアノテーションを追加したファイルの出力先パス
    @param: `search_range` - 新ファイルで旧ファイルからページがズレた際に前後で追跡するページ数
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
                blocks = [{"page_num": p, "rect": fitz.Rect(b[:4]), "text": b[4].strip()} 
                          for b in new_doc[p].get_text("blocks") if b[6] == 0]
                new_blocks_cache[p] = blocks
            range_blocks.extend(new_blocks_cache[p])
        return range_blocks

    for page_num in range(len(old_doc)):
        old_page = old_doc[page_num]
        old_page_blocks = [{"rect": fitz.Rect(b[:4]), "text": b[4].strip()} 
                           for b in old_page.get_text("blocks") if b[6] == 0]

        for annot in old_page.annots():
            old_rect = annot.rect
            old_anchor_block = get_anchor_block(deepcopy(old_rect), old_page_blocks)
            if not old_anchor_block:
                continue

            # 旧アノテーションの正確なテキストを取得
            old_annot_text = old_page.get_textbox(old_rect).strip()
            if not old_annot_text:
                continue

            target_new_blocks = get_new_blocks_in_range(page_num)
            new_anchor_block, sim_ratio = find_best_matching_block(old_anchor_block["text"], target_new_blocks)
            
            if new_anchor_block:
                # 文字列変異の追跡：旧値が新ブロックで何になったか
                updated_text, is_changed = get_updated_text(
                    old_anchor_block["text"], 
                    new_anchor_block["text"], 
                    old_annot_text
                )

                new_page = new_doc[new_anchor_block["page_num"]]
                
                # 更新されたテキストの正確な座標を新ブロック内から検索
                text_instances = new_page.search_for(updated_text, clip=new_anchor_block["rect"])
                
                if text_instances:
                    # 最初の矩形で初期化
                    draw_rect = fitz.Rect(text_instances[0])
                    
                    # 2つ目以降の矩形がある場合、それらをすべて包み込むように外枠を拡大する
                    for inst in text_instances[1:]:
                        draw_rect = draw_rect | fitz.Rect(inst)  #「|」演算子で矩形を合成（包摂）
                else:
                    # 検索失敗時のフォールバック（相対投影座標）
                    draw_rect = calculate_projected_rect(old_rect, old_anchor_block["rect"], new_anchor_block["rect"])

                new_annot = new_page.add_rect_annot(draw_rect)
                
                if is_changed:
                    new_annot.set_colors(colors={"stroke": (1, 0, 0)})
                    info_text = f"【更新あり】\n旧値: {old_annot_text}\n新値: {updated_text}"
                else:
                    new_annot.set_colors(colors={"stroke": (0, 0.8, 0)})
                    info_text = f"【維持】\n値: {old_annot_text}"

                new_annot.set_info(info={"title": "値の追跡", "content": info_text})
                new_annot.update()

    new_doc.save(output_pdf_path)
    old_doc.close()
    new_doc.close()
    print(f"処理が完了しました。出力ファイル: {output_pdf_path}")

# --- スクリプトの実行テスト ---
if __name__ == "__main__":
    # 使用する際はファイルパスを環境に合わせて変更してください
    basePath = Path(__file__).parent / 'dist' / 'trackAnnot'
    oldPath = basePath / 'oldSample.pdf'
    newPath = basePath / 'newSample.pdf'
    outputPath = basePath / 'track_annotated.pdf'
    
    # テスト用ファイルの存在チェック
    if oldPath.exists() and newPath.exists():
        track_and_transfer_annotations(oldPath, newPath, outputPath)
    else:
        print("エラー: 処理対象のPDFファイル（old_document.pdf / new_document.pdf）が配置されていません。")