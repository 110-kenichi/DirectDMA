#!/usr/bin/env python3
"""Tiled (.tmx) のタイルセットから、同じ絵のタイルを 1 つにまとめるツール。

使い方の例:
    python tiled_dedup.py E:\\Gradius
    python tiled_dedup.py stage1.tmx stage2.tmx --flip hv --remove-unused

詳しくは同じフォルダの README.md を参照してください。
必要なもの: Python 3.8 以上、Pillow (pip install pillow)
"""

import argparse
import base64
import copy
import glob
import gzip
import hashlib
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zlib

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("Pillow が必要です。  pip install pillow  を実行してください。")

# ---------------------------------------------------------------------------
# GID のフラグ
# ---------------------------------------------------------------------------

FLIP_H = 0x80000000
FLIP_V = 0x40000000
FLIP_D = 0x20000000
ROT_HEX = 0x10000000  # 六角形マップの 120 度回転
FLAG_MASK = 0xF0000000
GID_MASK = 0x0FFFFFFF

# 変換は 3 ビットで表す (Tiled の GID 上位ビットと同じ並び)
#   bit2 = 左右反転(H)  bit1 = 上下反転(V)  bit0 = 対角反転(D: x/y 入れ替え)
# Tiled は D → H → V の順に適用する。
T_IDENTITY = 0
ALL_T = list(range(8))
HV_T = [0, 2, 4, 6]  # D を含まない変換


def flags_of(gid):
    return (gid >> 29) & 7


def apply_flags(img, f):
    if f & 1:
        img = img.transpose(Image.Transpose.TRANSPOSE)
    if f & 4:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if f & 2:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return img


def _build_compose_table():
    """COMPOSE[F][T] = 「T を適用したあと F を適用」と同じ結果になる 1 つの変換。"""
    base = Image.frombytes("L", (3, 3), bytes(range(9)))
    shapes = [apply_flags(base, f).tobytes() for f in range(8)]
    assert len(set(shapes)) == 8
    table = [[0] * 8 for _ in range(8)]
    for f in range(8):
        for t in range(8):
            table[f][t] = shapes.index(apply_flags(apply_flags(base, t), f).tobytes())
    return table


COMPOSE = _build_compose_table()


class ToolError(Exception):
    pass


def log(msg=""):
    print(msg, flush=True)


def warn(msg):
    print("警告: " + msg, file=sys.stderr, flush=True)


def to_posix_rel(path, start):
    return os.path.relpath(path, start).replace(os.sep, "/")


# ---------------------------------------------------------------------------
# レイヤーデータの読み書き
# ---------------------------------------------------------------------------


def _zstd():
    try:
        from compression import zstd  # Python 3.14+
        return zstd.decompress, zstd.compress
    except ImportError:
        pass
    try:
        import zstandard
        return (lambda b: zstandard.ZstdDecompressor().decompressobj().decompress(b),
                lambda b: zstandard.ZstdCompressor().compress(b))
    except ImportError:
        raise ToolError("zstd 圧縮のレイヤーを読むには  pip install zstandard  が必要です")


def decompress(raw, comp):
    if not comp:
        return raw
    if comp == "zlib":
        return zlib.decompress(raw)
    if comp == "gzip":
        return gzip.decompress(raw)
    if comp == "zstd":
        return _zstd()[0](raw)
    raise ToolError("未対応の圧縮形式です: %s" % comp)


def compress(raw, comp):
    if not comp:
        return raw
    if comp == "zlib":
        return zlib.compress(raw, 9)
    if comp == "gzip":
        return gzip.compress(raw, 9, mtime=0)
    if comp == "zstd":
        return _zstd()[1](raw)
    raise ToolError("未対応の圧縮形式です: %s" % comp)


def _split_ws(text):
    text = text or ""
    body = text.strip()
    if not body:
        return text, "", ""
    start = text.index(body)
    return text[:start], body, text[start + len(body):]


class GidBlock:
    """<data> または <chunk> 1 つぶんの GID 列。"""

    def __init__(self, elem, encoding, compression, width):
        self.elem = elem
        self.encoding = encoding
        self.compression = compression
        self.width = width
        self.gids = self._decode()

    def _decode(self):
        e = self.elem
        if self.encoding is None:
            return [int(t.get("gid", "0")) for t in e.findall("tile")]
        if self.encoding == "csv":
            return [int(x) for x in (e.text or "").replace("\n", " ").split(",") if x.strip()]
        if self.encoding == "base64":
            raw = decompress(base64.b64decode("".join((e.text or "").split())), self.compression)
            if len(raw) % 4:
                raise ToolError("base64 レイヤーデータの長さが不正です")
            return list(struct.unpack("<%dI" % (len(raw) // 4), raw))
        raise ToolError("未対応のエンコーディングです: %s" % self.encoding)

    def store(self, gids):
        e = self.elem
        if self.encoding is None:
            for t, g in zip(e.findall("tile"), gids):
                if g:
                    t.set("gid", str(g))
                elif "gid" in t.attrib:
                    del t.attrib["gid"]
            return
        pre, _, post = _split_ws(e.text)
        if self.encoding == "csv":
            w = self.width or len(gids) or 1
            rows = [",".join(str(g) for g in gids[i:i + w]) for i in range(0, len(gids), w)]
            body = ",\n".join(rows)
            e.text = (pre or "\n") + body + (post or "\n")
        else:
            raw = struct.pack("<%dI" % len(gids), *gids)
            body = base64.b64encode(compress(raw, self.compression)).decode("ascii")
            e.text = pre + body + post


def gid_blocks_of_layer(layer):
    data = layer.find("data")
    if data is None:
        return []
    enc = data.get("encoding")
    comp = data.get("compression")
    chunks = data.findall("chunk")
    if chunks:
        return [GidBlock(c, enc, comp, int(c.get("width", "0"))) for c in chunks]
    return [GidBlock(data, enc, comp, int(layer.get("width", "0")))]


def walk_layers(parent):
    """マップ内のレイヤーを (グループの中も含めて) 文書順に返す。"""
    for child in parent:
        if child.tag == "group":
            yield from walk_layers(child)
        elif child.tag in ("layer", "objectgroup", "imagelayer"):
            yield child


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------


def normalize_for_compare(img):
    """完全に透明なピクセルの色の違いは無視して比較できるようにする。"""
    if img.mode in ("RGBA", "LA"):
        img = img.copy()
        mask = img.getchannel("A").point(lambda v: 255 if v == 0 else 0)
        img.paste((0, 0, 0, 0) if img.mode == "RGBA" else (0, 0), mask=mask)
    return img


def digest(img):
    return hashlib.sha1(img.tobytes()).digest()


# ---------------------------------------------------------------------------
# タイルセット
# ---------------------------------------------------------------------------


class Tileset:
    def __init__(self, elem, base_dir, tsx_path=None, label=""):
        self.elem = elem              # <tileset> 要素 (外部なら .tsx のルート)
        self.base_dir = base_dir      # image source の基準フォルダ
        self.tsx_path = tsx_path      # 外部タイルセットなら .tsx のパス
        self.label = label
        self.name = elem.get("name", "")
        self.tw = int(elem.get("tilewidth", "0"))
        self.th = int(elem.get("tileheight", "0"))
        self.margin = int(elem.get("margin", "0"))
        self.spacing = int(elem.get("spacing", "0"))
        self.image_elem = elem.find("image")
        self.processable = False
        self.skip_reason = ""
        # 使用状況 (全マップぶん)
        self.used = set()
        self.used_by_object = set()
        self.in_hex_map = False
        self.invalid = {}       # (マップ名, レイヤー名) -> 範囲外のマス数
        self.invalid_max = -1
        # 処理結果
        self.mapping = None   # 旧ID -> (代表の番号, 変換)
        self.new_index = None  # 代表の番号 -> 新ID (削除なら None)
        self.new_count = None
        self.out_tsx_path = None
        self.out_png_path = None
        self.sheet = None
        self.cmp_tiles = None
        self.tiles = None
        self.count = 0

        if self.image_elem is None:
            self.skip_reason = "画像コレクション形式のため対象外"
        elif self.image_elem.get("source") is None:
            self.skip_reason = "埋め込み画像データのため対象外"
        elif self.tw <= 0 or self.th <= 0:
            self.skip_reason = "タイルサイズが不正"
        else:
            self.image_path = os.path.normpath(
                os.path.join(base_dir, self.image_elem.get("source")))
            self.processable = True

    @property
    def ident(self):
        if self.tsx_path:
            return ("tsx", os.path.normcase(os.path.realpath(self.tsx_path)))
        return ("embedded", self.name, self.span())

    def span(self):
        """GID の範囲として占める数 (未処理のタイルセット用)。"""
        n = int(self.elem.get("tilecount", "0"))
        for t in self.elem.findall("tile"):
            n = max(n, int(t.get("id")) + 1)
        return n

    def load_image(self):
        if not self.processable or self.sheet is not None:
            return
        if not os.path.exists(self.image_path):
            raise ToolError("タイルセット画像が見つかりません: %s" % self.image_path)
        sheet = Image.open(self.image_path)
        sheet.load()
        self.sheet = sheet
        w, h = sheet.size
        step_x, step_y = self.tw + self.spacing, self.th + self.spacing
        fit_cols = max(0, (w - self.margin + self.spacing) // step_x)
        fit_rows = max(0, (h - self.margin + self.spacing) // step_y)
        # Tiled と同じく、.tsx の tilecount / columns ではなく実際の画像サイズから切り出す
        # (PNG を描き足したあと .tsx が保存し直されていないと、記載の値は古いままになる)
        self.columns = fit_cols
        self.count = fit_cols * fit_rows
        declared = self.elem.get("tilecount")
        if declared and int(declared) != self.count:
            warn("%s: .tsx の記載は tilecount=%s ですが、画像からは %d 枚切り出せます。"
                 "Tiled と同じく画像の %d 枚として扱います"
                 % (self.label, declared, self.count, self.count))
        cmp_sheet = normalize_for_compare(sheet)
        self.tiles, self.cmp_tiles = [], []
        for i in range(self.count):
            x = self.margin + (i % self.columns) * step_x
            y = self.margin + (i // self.columns) * step_y
            box = (x, y, x + self.tw, y + self.th)
            self.tiles.append(sheet.crop(box))
            self.cmp_tiles.append(cmp_sheet.crop(box))

    # -- 最適化 ------------------------------------------------------------

    def tile_elems(self):
        return {int(t.get("id")): t for t in self.elem.findall("tile")}

    def _wang_membership(self):
        result = {}
        for si, ws in enumerate(self.elem.findall("wangsets/wangset")):
            for wt in ws.findall("wangtile"):
                result.setdefault(int(wt.get("tileid")), []).append(
                    (si, wt.get("wangid"), wt.get("hflip"), wt.get("vflip"), wt.get("dflip")))
        return result

    @staticmethod
    def _canonical(tile_elem):
        if tile_elem is None:
            return ""
        e = copy.deepcopy(tile_elem)
        e.attrib.pop("id", None)
        for sub in e.iter():
            if sub.tag in ("objectgroup", "object"):
                sub.attrib.pop("id", None)
            sub.text = (sub.text or "").strip() or None
            sub.tail = None
        return ET.tostring(e, encoding="unicode")

    def optimize(self, flip_mode, ignore_metadata, remove_unused):
        self.load_image()
        elems = self.tile_elems()
        wang = self._wang_membership()

        anim_frames = set()
        for t in elems.values():
            for fr in t.findall("animation/frame"):
                anim_frames.add(int(fr.get("tileid")))

        square = self.tw == self.th
        if flip_mode == "all":
            base_allowed = ALL_T if square else HV_T
        elif flip_mode == "hv":
            base_allowed = HV_T
        else:
            base_allowed = [T_IDENTITY]
        if self.in_hex_map and base_allowed != [T_IDENTITY]:
            warn("%s: 六角形マップで使われているため反転による統合は行いません" % self.label)
            base_allowed = [T_IDENTITY]

        reps = []          # 代表の旧ID
        lookup = {}        # (メタデータ, 画像) -> [(代表の番号, 変換)]
        mapping = []
        merged_flip = 0
        for i in range(self.count):
            te = elems.get(i)
            meta = "" if ignore_metadata else (self._canonical(te) + repr(wang.get(i)))
            allowed = base_allowed
            if te is not None and (te.find("objectgroup") is not None
                                   or te.find("animation") is not None):
                allowed = [T_IDENTITY]      # 当たり判定・アニメは反転させられない
            elif i in anim_frames:
                allowed = [T_IDENTITY]      # アニメのフレームには反転フラグを付けられない
            elif i in self.used_by_object:
                allowed = [t for t in allowed if not t & 1]  # オブジェクトは対角反転不可

            img = self.cmp_tiles[i]
            found = None
            cands = lookup.get((meta, digest(img)), [])
            for r, t in sorted(cands, key=lambda c: c[1] != T_IDENTITY):
                if t in allowed and apply_flags(self.cmp_tiles[reps[r]], t).tobytes() == img.tobytes():
                    found = (r, t)
                    break
            if found is None:
                found = (len(reps), T_IDENTITY)
                reps.append(i)
                for t in base_allowed:
                    key = (meta, digest(apply_flags(img, t)))
                    lookup.setdefault(key, []).append((found[0], t))
            elif found[1] != T_IDENTITY:
                merged_flip += 1
            mapping.append(found)

        # 使われている代表 (アニメのフレームも含む)
        if remove_unused:
            keep = set()
            for i in self.used:
                if i < self.count:
                    keep.add(mapping[i][0])
            for r in list(keep):
                for src_id, (rr, _) in enumerate(mapping):
                    if rr != r or src_id not in elems:
                        continue
                    for fr in elems[src_id].findall("animation/frame"):
                        fid = int(fr.get("tileid"))
                        if fid < self.count:
                            keep.add(mapping[fid][0])
        else:
            keep = set(range(len(reps)))

        new_index = [None] * len(reps)
        n = 0
        for r in range(len(reps)):
            if r in keep:
                new_index[r] = n
                n += 1

        self.mapping = mapping
        self.reps = reps
        self.new_index = new_index
        self.new_count = n
        self.stats = {
            "before": self.count,
            "unique": len(reps),
            "merged": self.count - len(reps),
            "merged_flip": merged_flip,
            "removed_unused": len(reps) - n,
            "after": n,
        }
        if n == 0:
            raise ToolError("%s: 残るタイルが 0 枚になりました (--remove-unused を外してください)"
                            % self.label)

    def new_local(self, old_id):
        """旧ID -> (新ID, 変換)。削除されたタイルなら (None, 変換)。"""
        if old_id >= self.count:
            raise ToolError("%s: タイルID %d はタイルセットの範囲外です" % (self.label, old_id))
        r, t = self.mapping[old_id]
        return self.new_index[r], t

    def _ref(self, old_id):
        """単純な参照 (アイコン等) の付け替え。対応できなければ -1。"""
        if old_id < 0 or old_id >= self.count:
            return -1
        nid, t = self.new_local(old_id)
        return -1 if nid is None or t != T_IDENTITY else nid

    def rewrite(self, columns_opt):
        """タイルセット要素と画像を作り直す。"""
        elems = self.tile_elems()
        n = self.new_count

        # <tile> 要素
        groups = {}
        for old_id, (r, t) in enumerate(self.mapping):
            groups.setdefault(r, []).append((old_id, t))
        conflicts = 0
        new_elems = []
        for r, members in sorted(groups.items()):
            nid = self.new_index[r]
            if nid is None:
                continue
            rep_id = self.reps[r]
            chosen = elems.get(rep_id)
            if chosen is None:
                for old_id, t in members:
                    if old_id in elems and t == T_IDENTITY:
                        chosen = elems[old_id]
                        break
            for old_id, _ in members:
                if old_id in elems and chosen is not None and \
                        self._canonical(elems[old_id]) != self._canonical(chosen):
                    conflicts += 1
                elif old_id in elems and chosen is None:
                    conflicts += 1
            if chosen is None:
                continue
            e = copy.deepcopy(chosen)
            e.set("id", str(nid))
            for fr in e.findall("animation/frame"):
                fid = self._ref(int(fr.get("tileid")))
                if fid < 0:
                    raise ToolError("%s: アニメーションのフレームを付け替えできません" % self.label)
                fr.set("tileid", str(fid))
            new_elems.append(e)
        if conflicts:
            warn("%s: 内容の異なるタイル設定 (プロパティ・当たり判定など) %d 件を、"
                 "統合先のタイルの設定にそろえました" % (self.label, conflicts))

        children = list(self.elem)
        insert_at = None
        for idx, c in enumerate(children):
            if c.tag == "tile":
                if insert_at is None:
                    insert_at = idx
                self.elem.remove(c)
        if insert_at is None:
            children = list(self.elem)
            insert_at = len(children)
            for idx, c in enumerate(children):
                if c.tag == "wangsets":
                    insert_at = idx
                    break
        tail = children[insert_at - 1].tail if insert_at and children else "\n "
        for k, e in enumerate(new_elems):
            e.tail = tail
            self.elem.insert(insert_at + k, e)

        # ワンセット / 旧テレイン
        for ws in self.elem.findall("wangsets/wangset"):
            if "tile" in ws.attrib:
                ws.set("tile", str(self._ref(int(ws.get("tile")))))
            for wc in ws.findall("wangcolor"):
                if "tile" in wc.attrib:
                    wc.set("tile", str(self._ref(int(wc.get("tile")))))
            seen = set()
            for wt in ws.findall("wangtile"):
                nid = self._ref(int(wt.get("tileid")))
                if nid < 0 or nid in seen:
                    ws.remove(wt)
                else:
                    seen.add(nid)
                    wt.set("tileid", str(nid))
        for tr in self.elem.findall("terraintypes/terrain"):
            if "tile" in tr.attrib:
                tr.set("tile", str(self._ref(int(tr.get("tile")))))

        # 画像
        cols = columns_opt or self.columns
        cols = max(1, min(cols, n)) if columns_opt else max(1, cols)
        rows = (n + cols - 1) // cols
        w = 2 * self.margin + cols * self.tw + (cols - 1) * self.spacing
        h = 2 * self.margin + rows * self.th + (rows - 1) * self.spacing
        src = self.sheet
        fill = 0
        trans = self.image_elem.get("trans")
        if src.mode == "RGBA":
            fill = (0, 0, 0, 0)
        elif src.mode == "P" and isinstance(src.info.get("transparency"), int):
            fill = src.info["transparency"]
        elif src.mode == "RGB" and trans:
            fill = tuple(int(trans.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4))
        out = Image.new(src.mode, (w, h), fill)
        if src.mode == "P":
            out.putpalette(src.palette)
        for r, rep_id in enumerate(self.reps):
            nid = self.new_index[r]
            if nid is None:
                continue
            x = self.margin + (nid % cols) * (self.tw + self.spacing)
            y = self.margin + (nid // cols) * (self.th + self.spacing)
            out.paste(self.tiles[rep_id], (x, y))
        out.info = {k: v for k, v in src.info.items()
                    if k in ("transparency", "icc_profile", "dpi", "gamma")}
        self.out_image = out

        # Tiled は画像の格子ぶん (最後の行の空きも含む) をタイルとして扱うので、それに合わせる
        self.new_span = cols * rows
        self.elem.set("tilecount", str(self.new_span))
        self.elem.set("columns", str(cols))
        self.image_elem.set("width", str(w))
        self.image_elem.set("height", str(h))

    def save_image(self):
        info = self.out_image.info
        params = {k: info[k] for k in ("transparency", "icc_profile", "dpi") if k in info}
        self.out_image.save(self.out_png_path, "PNG", optimize=True, **params)


# ---------------------------------------------------------------------------
# マップ
# ---------------------------------------------------------------------------


class TiledMap:
    def __init__(self, path, tsx_cache):
        self.path = os.path.normpath(path)
        self.dir = os.path.dirname(os.path.abspath(self.path))
        self.tree = ET.parse(self.path)
        self.root = self.tree.getroot()
        if self.root.tag != "map":
            raise ToolError("%s は Tiled のマップではありません" % path)
        self.orientation = self.root.get("orientation", "orthogonal")
        self.clear_invalid = False
        self.tilesets = []  # [(firstgid, Tileset, <tileset> 要素 in map)]
        for i, te in enumerate(self.root.findall("tileset")):
            firstgid = int(te.get("firstgid"))
            source = te.get("source")
            if source:
                tsx = os.path.normpath(os.path.join(self.dir, source))
                key = os.path.normcase(os.path.realpath(tsx))
                ts = tsx_cache.get(key)
                if ts is None:
                    if not os.path.exists(tsx):
                        raise ToolError("タイルセットが見つかりません: %s" % tsx)
                    tsx_tree = ET.parse(tsx)
                    ts = Tileset(tsx_tree.getroot(), os.path.dirname(os.path.abspath(tsx)),
                                 tsx_path=tsx, label=os.path.basename(tsx))
                    ts.tree = tsx_tree
                    tsx_cache[key] = ts
            else:
                # 複数のマップに同じ内容で埋め込まれたタイルセットは 1 つとして扱う
                c = copy.deepcopy(te)
                c.attrib.pop("firstgid", None)
                img = c.find("image")
                if img is not None and img.get("source"):
                    img.set("source", os.path.normcase(os.path.realpath(
                        os.path.join(self.dir, img.get("source")))))
                key = ("embedded", Tileset._canonical(c))
                ts = tsx_cache.get(key)
                if ts is None:
                    ts = Tileset(te, self.dir,
                                 label="%s 内の %s" % (os.path.basename(self.path),
                                                      te.get("name") or "#%d" % i))
                    tsx_cache[key] = ts
            self.tilesets.append((firstgid, ts, te))
        self.tilesets.sort(key=lambda x: x[0])

    def resolve(self, gid):
        g = gid & GID_MASK
        found = None
        for firstgid, ts, _ in self.tilesets:
            if firstgid <= g:
                found = (ts, g - firstgid, firstgid)
            else:
                break
        if found is None:
            raise ToolError("%s: GID %d に対応するタイルセットがありません" % (self.path, g))
        return found

    def tile_layers(self):
        for layer in walk_layers(self.root):
            if layer.tag == "layer":
                yield layer

    def tile_objects(self):
        for layer in walk_layers(self.root):
            if layer.tag == "objectgroup":
                for obj in layer.findall("object"):
                    yield obj

    def scan_usage(self):
        hexmap = self.orientation == "hexagonal"
        for _, ts, _ in self.tilesets:
            if hexmap:
                ts.in_hex_map = True
        mapname = os.path.basename(self.path)

        def check(ts, local, where):
            if ts.processable:
                ts.load_image()
                if local >= ts.count:
                    key = (mapname, where)
                    ts.invalid[key] = ts.invalid.get(key, 0) + 1
                    ts.invalid_max = max(ts.invalid_max, local)
                    return False
            return True

        for layer in self.tile_layers():
            where = "レイヤー「%s」" % layer.get("name", "")
            for block in gid_blocks_of_layer(layer):
                for gid in block.gids:
                    if gid & GID_MASK:
                        ts, local, _ = self.resolve(gid)
                        if check(ts, local, where):
                            ts.used.add(local)
        templates = 0
        for obj in self.tile_objects():
            if obj.get("template"):
                templates += 1
            gid = int(obj.get("gid", "0"))
            if gid & GID_MASK:
                ts, local, _ = self.resolve(gid)
                if check(ts, local, "タイルオブジェクト"):
                    ts.used.add(local)
                    ts.used_by_object.add(local)
        if templates:
            warn("%s: テンプレート (.tx) を使ったオブジェクトが %d 個あります。"
                 "テンプレート側は書き換えません" % (self.path, templates))

    def signatures(self):
        """各セル・各タイルオブジェクトの見た目の一覧 (検証用)。"""
        cache = {}

        def sig(gid):
            if gid not in cache:
                if not gid & GID_MASK:
                    cache[gid] = None
                else:
                    ts, local, _ = self.resolve(gid)
                    if ts.processable:
                        ts.load_image()
                        if local >= ts.count:
                            if not self.clear_invalid:
                                raise ToolError("%s: GID %d がタイルセットの範囲外です"
                                                % (self.path, gid))
                            cache[gid] = None  # 空のマスとして扱う
                            return None
                        img = apply_flags(ts.cmp_tiles[local], flags_of(gid))
                        cache[gid] = (gid & ROT_HEX, img.size, digest(img))
                    else:
                        cache[gid] = (ts.ident, local, gid & FLAG_MASK)
            return cache[gid]

        out = []
        for layer in self.tile_layers():
            for block in gid_blocks_of_layer(layer):
                out.append([sig(g) for g in block.gids])
        out.append([sig(int(o.get("gid", "0"))) for o in self.tile_objects()])
        return out

    def rewrite(self, out_path):
        # 新しい firstgid
        new_first = {}
        next_gid = self.tilesets[0][0] if self.tilesets else 1
        for firstgid, ts, te in self.tilesets:
            new_first[id(ts)] = next_gid
            te.set("firstgid", str(next_gid))
            next_gid += ts.new_span if ts.mapping is not None else ts.span()
            if ts.mapping is not None and ts.tsx_path:
                te.set("source", to_posix_rel(ts.out_tsx_path, os.path.dirname(out_path)))
            if ts.mapping is not None and not ts.tsx_path:
                if te is not ts.elem:  # 他のマップと共有している埋め込みタイルセット
                    tail = te.tail
                    te.clear()
                    te.attrib.update(ts.elem.attrib)
                    te.text = ts.elem.text
                    te.extend(copy.deepcopy(list(ts.elem)))
                    te.set("firstgid", str(new_first[id(ts)]))
                    te.tail = tail
                te.find("image").set("source", to_posix_rel(
                    ts.out_png_path, os.path.dirname(os.path.abspath(out_path))))

        def remap(gid):
            if not gid & GID_MASK:
                return gid
            ts, local, _ = self.resolve(gid)
            base = new_first[id(ts)]
            if ts.mapping is None:
                return (base + local) | (gid & FLAG_MASK)
            if local >= ts.count and self.clear_invalid:
                return 0
            nid, t = ts.new_local(local)
            if nid is None:
                raise ToolError("%s: 使用中のタイルが削除されました (内部エラー)" % self.path)
            f = COMPOSE[flags_of(gid)][t]
            return (base + nid) | (f << 29) | (gid & ROT_HEX)

        # 先に全部計算してから書き込む (resolve は旧 firstgid を使うため)
        blocks = []
        for layer in self.tile_layers():
            for block in gid_blocks_of_layer(layer):
                blocks.append((block, [remap(g) for g in block.gids]))
        objs = []
        for obj in self.tile_objects():
            gid = int(obj.get("gid", "0"))
            if gid & GID_MASK:
                objs.append((obj, remap(gid)))
        for block, gids in blocks:
            block.store(gids)
        for obj, gid in objs:
            obj.set("gid", str(gid))
        self.out_path = out_path


def write_xml(tree_root, path):
    text = ET.tostring(tree_root, encoding="unicode")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(text)
        f.write("\n")


# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------


def collect_inputs(args_paths, suffix, in_place):
    result = []
    for p in args_paths:
        if os.path.isdir(p):
            files = sorted(glob.glob(os.path.join(p, "*.tmx")))
            if not in_place and suffix:
                files = [f for f in files if not f[:-4].endswith(suffix)]
            result.extend(files)
        elif any(c in p for c in "*?["):
            result.extend(sorted(glob.glob(p)))
        else:
            result.append(p)
    seen, unique = set(), []
    for p in result:
        k = os.path.normcase(os.path.abspath(p))
        if k not in seen:
            seen.add(k)
            unique.append(p)
    return unique


def out_name(path, suffix, in_place, claimed):
    stem, ext = os.path.splitext(path)
    base = path if in_place else stem + suffix + ext
    cand, n = base, 2
    while os.path.normcase(os.path.abspath(cand)) in claimed:
        b, e = os.path.splitext(base)
        cand = "%s_%d%s" % (b, n, e)
        n += 1
    claimed.add(os.path.normcase(os.path.abspath(cand)))
    return cand


def load_project(paths):
    cache = {}
    maps = [TiledMap(p, cache) for p in paths]
    tilesets = []
    for m in maps:
        for _, ts, _ in m.tilesets:
            if ts not in tilesets:
                tilesets.append(ts)
    return maps, tilesets


def describe_tileset(ts, firstgids):
    w, h = ts.sheet.size
    lines = [
        "  タイルセット: %s (firstgid=%s)" % (ts.label, ", ".join(sorted(set(firstgids)))),
        "  画像: %s  %dx%d ピクセル" % (ts.image_path, w, h),
        "  タイル %dx%d、margin=%d、spacing=%d → 横 %d 枚、画像に入るタイルは %d 枚 (ID 0〜%d)"
        % (ts.tw, ts.th, ts.margin, ts.spacing, ts.columns, ts.count, ts.count - 1),
        "  .tsx/.tmx の記載: tilecount=%s columns=%s 画像サイズ=%sx%s" % (
            ts.elem.get("tilecount", "なし"), ts.elem.get("columns", "なし"),
            ts.image_elem.get("width", "?"), ts.image_elem.get("height", "?")),
        "  使われている範囲外のタイルID: 最大 %d" % ts.invalid_max,
    ]
    for (mapname, where), n in sorted(ts.invalid.items()):
        lines.append("    %s の %s: %d マス" % (mapname, where, n))
    return "\n".join(lines)


def report_invalid(maps, tilesets, clear):
    bad = [ts for ts in tilesets if ts.invalid]
    if not bad:
        return
    parts = []
    for ts in bad:
        firstgids = [te.get("firstgid") for m in maps for _, t, te in m.tilesets if t is ts]
        parts.append(describe_tileset(ts, firstgids))
    text = "\n".join(parts)
    if clear:
        warn("タイルセット画像に無いタイル番号を使っているマスを空にします\n" + text)
    else:
        raise ToolError(
            "マップが、タイルセット画像に入っていないタイル番号を使っています。\n" + text +
            "\n\nタイルセット画像を作り直して小さくなった場合などに起きます (Tiled 上では空のマスになります)。"
            "\nそのマスを空にしてよければ --clear-invalid を付けて実行してください。")


def run(argv=None):
    ap = argparse.ArgumentParser(
        description="Tiled のタイルセットから同じ絵のタイルを 1 つにまとめ、マップを書き換えます。")
    ap.add_argument("inputs", nargs="+",
                    help=".tmx ファイル、またはそれが入ったフォルダ (複数可)")
    ap.add_argument("--suffix", default="_opt",
                    help="出力ファイル名に付ける文字列 (既定: _opt)")
    ap.add_argument("--in-place", action="store_true",
                    help="元のファイルを上書きする (事前にバックアップを取ってください)")
    ap.add_argument("--flip", choices=["none", "hv", "all"], default="none",
                    help="反転したタイルも同じとみなす。hv=上下左右反転、all=90度回転も (既定: none)")
    ap.add_argument("--remove-unused", action="store_true",
                    help="マップで使われていないタイルも削除する")
    ap.add_argument("--ignore-metadata", action="store_true",
                    help="プロパティや当たり判定が違っても絵が同じならまとめる")
    ap.add_argument("--columns", type=int, default=0,
                    help="出力するタイルセット画像の横のタイル数 (既定: 元と同じ)")
    ap.add_argument("--clear-invalid", action="store_true",
                    help="タイルセット画像の範囲外のタイル番号を使っているマスを空にする")
    ap.add_argument("--dry-run", action="store_true",
                    help="ファイルを書かずに結果だけ表示する")
    ap.add_argument("--no-verify", action="store_true",
                    help="書き出し後の検証を省略する")
    args = ap.parse_args(argv)

    if not args.in_place and not args.suffix:
        ap.error("--suffix を空にする場合は --in-place を指定してください")

    paths = collect_inputs(args.inputs, args.suffix, args.in_place)
    if not paths:
        raise ToolError("処理する .tmx ファイルが見つかりません")

    maps, tilesets = load_project(paths)
    for m in maps:
        m.clear_invalid = args.clear_invalid
        m.scan_usage()
    report_invalid(maps, tilesets, args.clear_invalid)

    before_sigs = None
    if not args.no_verify and not args.dry_run:
        before_sigs = [m.signatures() for m in maps]

    claimed = set()
    for ts in tilesets:
        if not ts.processable:
            log("・%s: %s" % (ts.label, ts.skip_reason))
            continue
        ts.optimize(args.flip, args.ignore_metadata, args.remove_unused)
        s = ts.stats
        detail = "重複 %d 枚" % s["merged"]
        if s["merged_flip"]:
            detail += " (うち反転 %d 枚)" % s["merged_flip"]
        if args.remove_unused:
            detail += "、未使用 %d 枚" % s["removed_unused"]
        log("・%s: %d 枚 → %d 枚 (%s)" % (ts.label, s["before"], s["after"], detail))
        ts.rewrite(args.columns)
        ts.out_png_path = out_name(ts.image_path, args.suffix, args.in_place, claimed)
        if ts.tsx_path:
            ts.out_tsx_path = out_name(ts.tsx_path, args.suffix, args.in_place, claimed)
            ts.image_elem.set("source", to_posix_rel(ts.out_png_path,
                                                     os.path.dirname(os.path.abspath(ts.out_tsx_path))))

    for m in maps:
        m.rewrite(out_name(m.path, args.suffix, args.in_place, claimed))

    if args.dry_run:
        log("\n--dry-run のためファイルは書き出していません")
        return 0

    log("")
    for ts in tilesets:
        if ts.mapping is None:
            continue
        ts.save_image()
        log("書き出し: %s" % ts.out_png_path)
        if ts.tsx_path:
            write_xml(ts.tree.getroot(), ts.out_tsx_path)
            log("書き出し: %s" % ts.out_tsx_path)
    for m in maps:
        write_xml(m.root, m.out_path)
        log("書き出し: %s" % m.out_path)

    if before_sigs is not None:
        new_maps, _ = load_project([m.out_path for m in maps])
        for m_old, m_new, sig_old in zip(maps, new_maps, before_sigs):
            sig_new = m_new.signatures()
            if sig_old != sig_new:
                raise ToolError("検証に失敗しました: %s の見た目が元と一致しません" % m_new.path)
        log("\n検証 OK: 書き出したマップの見た目は元のマップと完全に一致しています")
    return 0


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except AttributeError:
        pass
    try:
        sys.exit(run())
    except ToolError as e:
        print("エラー: %s" % e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
