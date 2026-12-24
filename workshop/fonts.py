"""The three typefaces, cut down to the letters the game uses and written straight into a style sheet.
python fonts.py folder out.css   (folder holds the .ttf files from github.com/google/fonts, all under the SIL Open Font License)"""
import sys, io, base64
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools import subset
src, out = sys.argv[1:3]; text = ''.join(map(chr, range(32, 127))) + "\u00a0\u2013\u2014\u2018\u2019\u201c\u201d\u2026\u00d7\u00b7"
css = ['/* The faces below are cut-down versions of: IM FELL English (c) 2007-2010 Igino Marini (www.iginomarini.com), here renamed "Stitched Roman" because its own name is reserved; Caveat Brush (c) 2015 Google; Grenze Gotisch (c) 2020 The Grenze Gotisch Project Authors, https://github.com/Omnibus-Type/Grenze-Gotisch. All under the SIL Open Font License 1.1: see css/OFL.txt */']
GG = 'grenzegotisch_GrenzeGotisch-wght.ttf'; DIGITS = '0123456789'
for name, file, style, wght, only, scale in (('Stitched Roman', 'imfellenglish_IMFeENrm28P.ttf', 'normal', 0, None, 1), ('Stitched Roman', 'imfellenglish_IMFeENit28P.ttf', 'italic', 0, None, 1), ('Stitched Roman', GG, 'normal', 430, DIGITS, 1.08), ('Stitched Roman', GG, 'italic', 380, DIGITS, 1.08), ('Caveat Brush', 'caveatbrush_CaveatBrush-Regular.ttf', 'normal', 0, None, 1), ('Grenze Gotisch', GG, 'normal', 700, None, 1)):
    f = TTFont(f'{src}/{file}'); f = instancer.instantiateVariableFont(f, {'wght': wght}) if wght else f
    if file == GG:      # figures as tall as capitals: the old hanging 0 looks like an o
        for t in f['cmap'].tables:
            for d, g in zip(DIGITS, 'zero one two three four five six seven eight nine'.split()):
                if ord(d) in t.cmap: t.cmap[ord(d)] = g + '.lf'
    if scale != 1: f['head'].unitsPerEm = round(f['head'].unitsPerEm / scale)
    if name == 'Stitched Roman':
        for n in f['name'].names:
            if n.nameID in (1, 2, 3, 4, 6, 16, 17): n.string = {2: style.title(), 17: style.title(), 6: 'StitchedRoman-' + style.title()}.get(n.nameID, 'Stitched Roman')
    o = subset.Options(); o.flavor = 'woff2'; o.layout_features = [] if only else ['kern', 'liga', 'mark']; o.hinting = False; o.name_IDs = [0, 1, 2, 4, 6, 13, 14]; s = subset.Subsetter(o); s.populate(text=only or text); s.subset(f); f.flavor = 'woff2'; b = io.BytesIO(); f.save(b); print(name, style, only or '', len(b.getvalue()))
    css.append(f"@font-face{{font-family:'{name}';font-style:{style};font-display:swap;{'unicode-range:U+30-39;' if only else ''}src:url(data:font/woff2;base64,{base64.b64encode(b.getvalue()).decode()}) format('woff2')}}")
open(out, 'w').write('\n'.join(css) + '\n')
