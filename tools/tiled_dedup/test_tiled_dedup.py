"""tiled_dedup.py のテスト。  python -m unittest test_tiled_dedup  (このフォルダで実行)"""

import base64
import gzip
import os
import random
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiled_dedup  # noqa: E402

TW = 8


def make_tile(seed, mode="RGBA"):
    rnd = random.Random(seed)
    img = Image.new("RGBA", (TW, TW))
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256),
                  255 if rnd.random() > 0.2 else 0) for _ in range(TW * TW)])
    return img


def make_p_tile(seed):
    rnd = random.Random(seed)
    img = Image.new("P", (TW, TW))
    img.putdata([rnd.randrange(16) for _ in range(TW * TW)])
    return img


def build_sheet(tiles, cols, margin=0, spacing=0):
    rows = (len(tiles) + cols - 1) // cols
    w = 2 * margin + cols * TW + (cols - 1) * spacing
    h = 2 * margin + rows * TW + (rows - 1) * spacing
    sheet = Image.new(tiles[0].mode, (w, h))
    if tiles[0].mode == "P":
        sheet.putpalette([v for i in range(16) for v in (i * 16, 255 - i * 16, i * 7)])
    for i, t in enumerate(tiles):
        sheet.paste(t, (margin + (i % cols) * (TW + spacing), margin + (i // cols) * (TW + spacing)))
    return sheet


# --- 独立した簡易レンダラー (ツールのコードは使わない) ---------------------------

def decode_data(data, width):
    enc, comp = data.get("encoding"), data.get("compression")
    if enc is None:
        return [int(t.get("gid", "0")) for t in data.findall("tile")]
    if enc == "csv":
        return [int(x) for x in data.text.replace("\n", "").split(",")]
    raw = base64.b64decode(data.text.strip())
    raw = {"zlib": zlib.decompress, "gzip": gzip.decompress, None: lambda b: b}[comp](raw)
    return list(struct.unpack("<%dI" % (len(raw) // 4), raw))


def render(tmx):
    """マップ全体をセルごとの画素列 (完全透明は (0,0,0,0) に正規化) に変換する。"""
    d = os.path.dirname(tmx)
    root = ET.parse(tmx).getroot()
    sets = []
    for te in root.findall("tileset"):
        el, base = te, d
        if te.get("source"):
            p = os.path.join(d, te.get("source"))
            el, base = ET.parse(p).getroot(), os.path.dirname(p)
        img_el = el.find("image")
        sheet = Image.open(os.path.join(base, img_el.get("source"))).convert("RGBA")
        sets.append((int(te.get("firstgid")), el, sheet))
    sets.sort(key=lambda s: s[0])

    def tile_pixels(gid):
        if gid & 0x0FFFFFFF == 0:
            return None
        g = gid & 0x0FFFFFFF
        fg, el, sheet = [s for s in sets if s[0] <= g][-1]
        lid = g - fg
        assert lid < int(el.get("tilecount")), "gid out of range"
        cols, m, sp = int(el.get("columns")), int(el.get("margin", 0)), int(el.get("spacing", 0))
        x, y = m + (lid % cols) * (TW + sp), m + (lid // cols) * (TW + sp)
        px = sheet.load()
        out = []
        for oy in range(TW):
            for ox in range(TW):
                # 表示座標 (ox,oy) から元画像の座標を逆算: V, H, D の逆順に戻す
                sx, sy = ox, oy
                if gid & 0x40000000:
                    sy = TW - 1 - sy
                if gid & 0x80000000:
                    sx = TW - 1 - sx
                if gid & 0x20000000:
                    sx, sy = sy, sx
                p = px[x + sx, y + sy]
                out.append(p if p[3] else (0, 0, 0, 0))
        return tuple(out)

    result = []
    for layer in root.iter("layer"):
        data = layer.find("data")
        chunks = data.findall("chunk") or [data]
        for c in chunks:
            result.append([tile_pixels(g) for g in decode_data(c, 0)])
    for obj in root.iter("object"):
        result.append(tile_pixels(int(obj.get("gid", "0"))))
    return result


def flip_gid(gid, h=False, v=False, d=False):
    return gid | (0x80000000 if h else 0) | (0x40000000 if v else 0) | (0x20000000 if d else 0)


def csv(gids, w):
    return "\n" + ",\n".join(",".join(map(str, gids[i:i + w])) for i in range(0, len(gids), w)) + "\n"


def b64(gids, comp=None):
    raw = struct.pack("<%dI" % len(gids), *gids)
    if comp == "zlib":
        raw = zlib.compress(raw)
    elif comp == "gzip":
        raw = gzip.compress(raw)
    return "\n   " + base64.b64encode(raw).decode() + "\n  "


class Fixture:
    """重複・反転タイル入りのタイルセットと、色々な形式のレイヤーを持つマップ。"""

    def __init__(self, tmp):
        self.dir = tmp
        a, b, c, e = make_tile(1), make_tile(2), make_tile(3), make_tile(4)
        a_noise = a.copy()  # 透明部分の色だけ違う → 同じとみなす
        px = a_noise.load()
        for y in range(TW):
            for x in range(TW):
                if px[x, y][3] == 0:
                    px[x, y] = (9, 9, 9, 0)
        tiles = [
            a,                                         # 0
            b,                                         # 1
            a.copy(),                                  # 2 = 0 の重複
            a.transpose(Image.Transpose.FLIP_LEFT_RIGHT),   # 3 = 0 の左右反転
            b.transpose(Image.Transpose.FLIP_TOP_BOTTOM),   # 4 = 1 の上下反転
            c.transpose(Image.Transpose.ROTATE_90),    # 5 = 6 の回転 (順序に注意)
            c,                                         # 6
            a_noise,                                   # 7 = 0 と同じ見た目
            e,                                         # 8 (未使用)
            b.copy(),                                  # 9 = 1 の重複 (プロパティ付き)
            c.copy(),                                  # 10 = 6 の重複 (アニメ)
            a.copy(),                                  # 11 = 0 の重複 (当たり判定)
        ]
        os.makedirs(os.path.join(tmp, "gfx"))
        build_sheet(tiles, 4, margin=1, spacing=2).save(os.path.join(tmp, "gfx", "tiles.png"))
        with open(os.path.join(tmp, "gfx", "tiles.tsx"), "w") as f:
            f.write("""<?xml version="1.0" encoding="UTF-8"?>
<tileset version="1.10" tiledversion="1.11.0" name="tiles" tilewidth="8" tileheight="8" spacing="2" margin="1" tilecount="12" columns="4">
 <image source="tiles.png" width="40" height="30"/>
 <tile id="9">
  <properties>
   <property name="kind" value="b"/>
  </properties>
 </tile>
 <tile id="6">
  <animation>
   <frame tileid="6" duration="100"/>
   <frame tileid="1" duration="100"/>
  </animation>
 </tile>
 <tile id="10">
  <animation>
   <frame tileid="6" duration="100"/>
   <frame tileid="1" duration="100"/>
  </animation>
 </tile>
 <tile id="11">
  <objectgroup draworder="index" id="2">
   <object id="1" x="0" y="0" width="8" height="8"/>
  </objectgroup>
 </tile>
 <wangsets>
  <wangset name="w" type="corner" tile="2">
   <wangcolor name="c" color="#ff0000" tile="7" probability="1"/>
   <wangtile tileid="0" wangid="0,1,0,1,0,1,0,1"/>
   <wangtile tileid="2" wangid="0,1,0,1,0,1,0,1"/>
  </wangset>
 </wangsets>
</tileset>
""")
        # 2 つめ: パレット画像の埋め込みタイルセット
        p1, p2 = make_p_tile(10), make_p_tile(11)
        ptiles = [p1, p2, p1.copy(), p2.transpose(Image.Transpose.FLIP_LEFT_RIGHT), p1.copy()]
        build_sheet(ptiles, 5).save(os.path.join(tmp, "gfx", "pal.png"), transparency=0)
        self.ptiles = ptiles

        W, H = 6, 4
        rnd = random.Random(7)

        def rand_gids(n, first, count, flips):
            out = []
            for _ in range(n):
                g = first + rnd.choice([i for i in range(count) if i != 8])
                if flips and rnd.random() < 0.5:
                    g = flip_gid(g, rnd.random() < .5, rnd.random() < .5, rnd.random() < .5)
                if rnd.random() < 0.1:
                    g = 0
                out.append(g)
            return out

        l1 = rand_gids(W * H, 1, 12, True)
        l2 = rand_gids(W * H, 13, 5, True)
        l3 = rand_gids(W * H, 1, 12, False)
        l4 = rand_gids(W * H, 1, 12, True)
        ch1 = rand_gids(16, 1, 12, True)
        ch2 = rand_gids(16, 13, 5, False)
        tile_xml = "".join('<tile gid="%d"/>' % g if g else "<tile/>" for g in l4)
        with open(os.path.join(tmp, "stage1.tmx"), "w") as f:
            f.write("""<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" tiledversion="1.11.0" orientation="orthogonal" renderorder="right-down" width="%d" height="%d" tilewidth="8" tileheight="8" infinite="0" nextlayerid="9" nextobjectid="4">
 <tileset firstgid="1" source="gfx/tiles.tsx"/>
 <tileset firstgid="13" name="pal" tilewidth="8" tileheight="8" tilecount="5" columns="5">
  <image source="gfx/pal.png" width="40" height="8"/>
 </tileset>
 <layer id="1" name="csv" width="%d" height="%d">
  <data encoding="csv">%s</data>
 </layer>
 <group id="7" name="g">
  <layer id="2" name="zlib" width="%d" height="%d">
   <data encoding="base64" compression="zlib">%s</data>
  </layer>
  <layer id="3" name="gzip" width="%d" height="%d">
   <data encoding="base64" compression="gzip">%s</data>
  </layer>
 </group>
 <layer id="4" name="xml" width="%d" height="%d">
  <data>%s</data>
 </layer>
 <layer id="5" name="b64" width="%d" height="%d">
  <data encoding="base64">%s</data>
 </layer>
 <objectgroup id="6" name="obj">
  <object id="1" gid="%d" x="0" y="8" width="8" height="8"/>
  <object id="2" gid="%d" x="8" y="8" width="8" height="8"/>
  <object id="3" x="1" y="1" width="3" height="3"/>
 </objectgroup>
</map>
""" % (W, H, W, H, csv(l1, W), W, H, b64(l2, "zlib"), W, H, b64(l3, "gzip"),
                W, H, tile_xml, W, H, b64(l1),
                flip_gid(4, h=True), 12))
        with open(os.path.join(tmp, "stage2.tmx"), "w") as f:
            f.write("""<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" tiledversion="1.11.0" orientation="orthogonal" renderorder="right-down" width="4" height="4" tilewidth="8" tileheight="8" infinite="1" nextlayerid="2" nextobjectid="1">
 <tileset firstgid="1" source="gfx/tiles.tsx"/>
 <tileset firstgid="13" name="pal" tilewidth="8" tileheight="8" tilecount="5" columns="5">
  <image source="gfx/pal.png" width="40" height="8"/>
 </tileset>
 <layer id="1" name="inf" width="4" height="4">
  <data encoding="csv">
   <chunk x="0" y="0" width="4" height="4">%s</chunk>
   <chunk x="16" y="0" width="4" height="4">%s</chunk>
  </data>
 </layer>
</map>
""" % (csv(ch1, 4), csv(ch2, 4)))
        self.maps = [os.path.join(tmp, "stage1.tmx"), os.path.join(tmp, "stage2.tmx")]


def tileset_counts(tsx):
    root = ET.parse(tsx).getroot()
    return int(root.get("tilecount"))


class DedupTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)
        self.before = [render(m) for m in self.fx.maps]

    def tearDown(self):
        self._tmp.cleanup()

    def run_tool(self, *opts):
        rc = tiled_dedup.run(list(self.fx.maps) + list(opts))
        self.assertEqual(rc, 0)
        outs = [m[:-4] + "_opt.tmx" for m in self.fx.maps]
        for before, out in zip(self.before, outs):
            self.assertEqual(render(out), before, out)
        return outs

    def test_default(self):
        self.run_tool()
        # 0=2 (ワン設定も同じ)、6=10 (アニメ設定も同じ) がまとまる。7 はワン設定、9 はプロパティ、11 は当たり判定が違うので別
        # 10 枚 → 横 4 枚で 3 行。Tiled と同じく最後の行の空き 2 枚も tilecount に含める
        self.assertEqual(tileset_counts(os.path.join(self.fx.dir, "gfx", "tiles_opt.tsx")), 12)
        self.assertEqual(Image.open(os.path.join(self.fx.dir, "gfx", "tiles_opt.png")).size,
                         (2 * 1 + 4 * 8 + 3 * 2, 2 * 1 + 3 * 8 + 2 * 2))
        root = ET.parse(os.path.join(self.fx.dir, "stage1_opt.tmx")).getroot()
        pal = root.findall("tileset")[1]
        self.assertEqual(pal.get("tilecount"), "5")  # 3 枚 + 空き 2 枚
        self.assertEqual(root.findall("tileset")[1].get("firstgid"), "13")
        img = Image.open(os.path.join(self.fx.dir, "gfx", "pal_opt.png"))
        self.assertEqual(img.mode, "P")
        self.assertEqual(img.info.get("transparency"), 0)
        self.assertEqual(len(img.getpalette()), 16 * 3)  # パレット数 (4bit) を保つ
        # 2 つのマップに同じ内容で埋め込まれたタイルセットは同じ画像を共有する
        self.assertFalse(os.path.exists(os.path.join(self.fx.dir, "gfx", "pal_opt_2.png")))
        # 元ファイルは変更されていない
        self.assertEqual(tileset_counts(os.path.join(self.fx.dir, "gfx", "tiles.tsx")), 12)

    def test_flip_all(self):
        self.run_tool("--flip", "all")
        # 3→0, 4→1, 5→6 (6 は回転; ただし 6 はアニメのフレームなので 5 は代表に残る)
        n = tileset_counts(os.path.join(self.fx.dir, "gfx", "tiles_opt.tsx"))
        self.assertLess(n, 10)

    def test_flip_hv_remove_unused_ignore_meta(self):
        self.run_tool("--flip", "hv", "--remove-unused", "--ignore-metadata", "--columns", "3")
        root = ET.parse(os.path.join(self.fx.dir, "gfx", "tiles_opt.tsx")).getroot()
        self.assertEqual(root.get("columns"), "3")
        # アニメーションのフレームが範囲内を指している
        n = int(root.get("tilecount"))
        for fr in root.iter("frame"):
            self.assertLess(int(fr.get("tileid")), n)

    def test_in_place(self):
        tiled_dedup.run(list(self.fx.maps) + ["--in-place", "--flip", "hv"])
        for before, m in zip(self.before, self.fx.maps):
            self.assertEqual(render(m), before)

    def test_folder_input_skips_previous_output(self):
        tiled_dedup.run([self.fx.dir])
        paths = tiled_dedup.collect_inputs([self.fx.dir], "_opt", False)
        self.assertEqual(sorted(os.path.basename(p) for p in paths), ["stage1.tmx", "stage2.tmx"])

    def test_out_of_range_gid(self):
        # 画像に入っていないタイル番号 (tiles は 12 枚なので ID 12 以降は無い) を使うマップ
        path = self.fx.maps[0]
        with open(path) as f:
            text = f.read()
        text = text.replace('<object id="2" gid="12"', '<object id="2" gid="12"', 1)
        text = text.replace('<tileset firstgid="13" name="pal"', '<tileset firstgid="20" name="pal"')
        # firstgid をずらして、tiles.tsx の ID 12〜18 (範囲外) を使うマスを作る
        text = text.replace('encoding="csv">\n', 'encoding="csv">\n15,', 1)
        text = text.replace('compression="zlib">', 'compression="zlib" x="">', 1)
        with open(path, "w") as f:
            f.write(text.replace(' x="">', '>'))
        with self.assertRaises(tiled_dedup.ToolError) as cm:
            tiled_dedup.run([path, "--dry-run"])
        self.assertIn("画像に入るタイルは 12 枚", str(cm.exception))
        self.assertIn("--clear-invalid", str(cm.exception))
        self.assertEqual(tiled_dedup.run([path, "--clear-invalid"]), 0)

    def test_stale_tilecount_in_tsx(self):
        # PNG に描き足したが .tsx が古いまま (tilecount=8 columns=2) のケース。
        # Tiled は画像サイズから 12 枚として表示するので、ID 8〜11 も有効なタイル。
        tsx = os.path.join(self.fx.dir, "gfx", "tiles.tsx")
        with open(tsx) as f:
            text = f.read()
        with open(tsx, "w") as f:
            f.write(text.replace('tilecount="12" columns="4"', 'tilecount="8" columns="2"'))
        self.run_tool()  # 元の見た目 (12 枚として描画) と一致すること

    def test_compose_table(self):
        # 単位元
        for f in range(8):
            self.assertEqual(tiled_dedup.COMPOSE[f][0], f)
            self.assertEqual(tiled_dedup.COMPOSE[0][f], f)
        # Tiled の「右に 90 度回転」は H+D (= ビット 4|1)
        img = Image.frombytes("L", (2, 2), bytes([1, 2, 3, 4]))
        self.assertEqual(tiled_dedup.apply_flags(img, 5).tobytes(),
                         img.transpose(Image.Transpose.ROTATE_270).tobytes())


if __name__ == "__main__":
    unittest.main()
