"""Regenerate the README's dependency-free SVG illustrations."""
from html import escape
from math import cos, sin, pi
from pathlib import Path
import random

OUT = Path(__file__).resolve().parent


def svg(w, h, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">\n'
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>\n'
            f'{body}\n</svg>\n')


def write(name, content):
    (OUT / name).write_text(content, encoding="utf-8")


def txt(x, y, value, size=16, color="#172D40", weight=500, extra=""):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" {extra}>{escape(str(value))}</text>')


FONT = 'font-family="Segoe UI, Noto Sans KR, Malgun Gothic, Arial, sans-serif"'


def hero(ko):
    rng = random.Random(14)
    parts = ['''<defs>
      <linearGradient id="bg" x2="1" y2="1"><stop stop-color="#101A2B"/><stop offset=".6" stop-color="#14283B"/><stop offset="1" stop-color="#18394A"/></linearGradient>
      <linearGradient id="ink" x2="1" y2="1"><stop stop-color="#79F2D1"/><stop offset=".5" stop-color="#71CBEF"/><stop offset="1" stop-color="#A59AFF"/></linearGradient>
      <radialGradient id="halo"><stop stop-color="#43C9B5" stop-opacity=".20"/><stop offset="1" stop-color="#43C9B5" stop-opacity="0"/></radialGradient>
      <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#B3DCEB" stroke-opacity=".055"/></pattern>
      <clipPath id="clip"><rect width="1120" height="376" rx="22"/></clipPath>
    </defs><g clip-path="url(#clip)">
    <rect width="1120" height="376" fill="url(#bg)"/>
    <rect width="1120" height="376" fill="url(#grid)"/>
    <ellipse cx="855" cy="180" rx="275" ry="210" fill="url(#halo)"/>''']
    for _ in range(95):
        x, y = rng.uniform(620, 1110), rng.uniform(8, 368)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rng.uniform(.6, 1.5):.1f}" fill="#A8E5E7" opacity="{rng.uniform(.12,.5):.2f}"/>')
    # Project a torus into the page. Fine meridians and parallels form a woven surface.
    def project(u, v):
        x = (2.1 + .71*cos(v))*cos(u)
        y = (2.1 + .71*cos(v))*sin(u)
        z = .71*sin(v)
        a = .78
        yy, zz = y*cos(a)-z*sin(a), y*sin(a)+z*cos(a)
        b = -.29
        xx, yy = x*cos(b)-yy*sin(b), x*sin(b)+yy*cos(b)
        scale = 1 / (1 + zz*.035)
        return 855 + 76*xx*scale, 186 + 68*yy*scale, zz
    parts.append('<g fill="none" stroke="url(#ink)">')
    curves = []
    for i in range(76):
        curves.append([project(2*pi*i/76, 2*pi*j/100) for j in range(101)])
    for i in range(24):
        curves.append([project(2*pi*j/160, 2*pi*i/24) for j in range(161)])
    for points in sorted(curves, key=lambda p: sum(t[2] for t in p)/len(p), reverse=True):
        d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x,y,_ in points)
        opacity = .22 + .40 * (1 - (sum(t[2] for t in points)/len(points)+2.8)/5.6)
        parts.append(f'<path d="{d}" stroke-width="1.15" opacity="{opacity:.2f}"/>')
    parts.append('</g>')
    for u,v in [(0.3,1.2),(1.8,2.2),(3.2,0.4),(4.8,1.8),(5.6,3.4)]:
        x,y,_ = project(u,v)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#8DF9DE" opacity=".18"/><circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="#B4FFE8"/>')
    parts.append(f'<g {FONT}>')
    parts.append('<rect x="48" y="39" width="181" height="27" rx="13.5" fill="#203C48" stroke="#447368"/>')
    parts.append(txt(62,57,"AETHER  /  RESEARCH",11,"#9BEAD5",700,'letter-spacing="1.4"'))
    parts.append(txt(46,137,"Aether-8B-A500M",49,"#F4F8FF",700,'letter-spacing="-2"'))
    parts.append(txt(49,174,"한국어 중심의 희소 MoE 언어 모델" if ko else "Korean-first sparse mixture of experts",20,"#BBD0DF",500))
    parts.append('<path d="M49 205H553" stroke="#466173" stroke-opacity=".7"/>')
    for x, value, label in [(49,"8.002B","TOTAL PARAMETERS"),(225,"~499M","ACTIVE / TOKEN"),(404,"32","DECODER LAYERS")]:
        parts.append(txt(x,253,value,31,"#F1F7FF",700))
        parts.append(txt(x,277,label,10,"#98B6C8",700,'letter-spacing="1.1"'))
    parts.append(txt(49,338,"희소 전문가 라우팅  /  학습 연구 프로젝트" if ko else "Sparse expert routing  /  Training research project",14,"#8EDBC9",600))
    parts.append('</g></g>')
    return svg(1120,376,"Aether-8B-A500M","Sparse mixture of experts research project; 8.002B total parameters, approximately 499M active per token.",'\n'.join(parts))


def panel(w, h, kicker, title, subtitle):
    return ['''<defs><linearGradient id="paper" x2="1" y2="1"><stop stop-color="#F9FCFE"/><stop offset="1" stop-color="#EAF2F6"/></linearGradient></defs>''',
            f'<rect x=".5" y=".5" width="{w-1}" height="{h-1}" rx="20" fill="url(#paper)" stroke="#CFDFE8"/>',
            f'<g {FONT}>', txt(28,30,kicker,11,"#08786C",700,'letter-spacing="1.8"'),
            txt(28,62,title,25,"#142B3C",700), txt(28,86,subtitle,14,"#496476",500)]


ICONS = {
    "tokens": '<path d="M3 5h16M3 11h11M3 17h16"/>',
    "train": '<path d="M3 18l5-7 4 3 7-11M14 3h5v5"/>',
    "layers": '<path d="M2 7l9-5 9 5-9 5zM2 12l9 5 9-5M2 17l9 5 9-5"/>',
    "check": '<path d="M11 2l8 3v6c0 5-4 8-8 11-4-3-8-6-8-11V5zM7 11l3 3 5-6"/>',
    "revise": '<path d="M18 8a8 8 0 1 0 0 8M18 3v5h-5"/>',
    "gpu": '<rect x="3" y="4" width="16" height="14" rx="2"/><path d="M7 21v-3m4 3v-3m4 3v-3M7 8h8v6H7z"/>',
    "disk": '<ellipse cx="11" cy="5" rx="8" ry="3"/><path d="M3 5v12c0 4 16 4 16 0V5M3 11c0 4 16 4 16 0"/>',
}


def card(x,y,w,h,title,sub,accent="#087F73",icon=None):
    p = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="#FFFFFF" stroke="#D3E1E8"/>',
            f'<rect x="{x+12}" y="{y+13}" width="4" height="{h-26}" rx="2" fill="{accent}"/>',
            txt(x+26,y+33,title,18,"#172D40",700), txt(x+26,y+57,sub,13,"#486171",500)]
    if icon:
        p.append(f'<g transform="translate({x+w-37} {y+12})" fill="none" stroke="{accent}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICONS[icon]}</g>')
    return p


def arrow(x,y):
    return f'<path d="M{x} {y}h19m-6 -5 6 5-6 5" fill="none" stroke="#628393" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'


def model(ko=False):
    p = panel(1000,340,"01 / ARCHITECTURE","디코더 구조" if ko else "Decoder architecture",
              "32개 블록 · GQA · 희소 SwiGLU 전문가 · 어휘 가중치 공유" if ko else "32 blocks · GQA + sparse SwiGLU experts · tied vocabulary table")
    labels = ([("토큰 ID","65,536개"),("임베딩","랭크 1,024"),("출력 헤드","다음 토큰 로짓")] if ko else
              [("Token IDs","65,536 vocabulary"),("Embedding","Rank 1,024"),("Output head","Next-token logits")])
    for (x,w),(t,s) in zip([(28,150),(202,160),(820,152)],labels):
        p.extend(card(x,160,w,80,t,s))
    p.extend(['<rect x="386" y="110" width="410" height="205" rx="15" fill="#FFFFFF" stroke="#CBC5E9"/>',
              txt(404,140,"디코더 × 32" if ko else "Decoder × 32",19,"#43368C",700),
              txt(404,163,"GQA · Q 10 / KV 2 · RoPE" if ko else "GQA · 10 Q / 2 KV · RoPE",14,"#486171"),
              txt(404,190,"라우팅 전문가 108개" if ko else "108 routed experts",13,"#486171",600)])
    for i in range(108):
        x,y=404+(i%18)*15,201+(i//18)*13
        color = "#6554B5" if i in (24,76) else "#DCE5EE"
        p.append(f'<rect x="{x}" y="{y}" width="11" height="9" rx="2" fill="{color}"/>')
    p.extend(['<rect x="688" y="200" width="90" height="77" rx="9" fill="#E3F4EF" stroke="#B8DDD3"/>',
              txt(699,226,"공통 1개" if ko else "Shared × 1",13,"#08786C",700),
              txt(404,299,"보라색 2개 선택 / 토큰" if ko else "2 selected per token",12,"#6554B5",600)])
    p.extend(arrow(x,200) for x in (180,364,798))
    p.append(txt(28,330,"입력과 출력은 어휘 가중치를 공유합니다." if ko else "Input and output share vocabulary weights.",12,"#496476"))
    p.append('</g>')
    return svg(1000,340,"디코더 구조" if ko else "Decoder architecture","Token embeddings pass through 32 attention and sparse expert decoder blocks to the vocabulary head. Two of 108 routed experts are selected per token, alongside one shared expert.",'\n'.join(p))


def training(ko):
    labels = ([("토크나이저","한국어·영어 표본"),("사전학습","다음 토큰 예측"),("SFT","지시·대화·검증"),("평가","한국어·검증 확인")] if ko else
              [("Tokenizer","Korean / English samples"),("Pretraining","Next-token prediction"),("SFT","Instructions / checks"),("Evaluation","Korean / verification")])
    p = panel(1000,218,"02 / TRAINING", "학습 파이프라인" if ko else "Training pipeline",
              "기본 학습 계획 · 전체 규모 검증 전" if ko else "Default training plan · full-scale run unverified")
    for i,(t,s) in enumerate(labels):
        x=28+i*242
        p.extend(card(x,111,218,80,t,s,["#087F73","#087F73","#6554B5","#A66A14"][i],["tokens","train","layers","check"][i]))
        if i<3:
            p.append(arrow(x+220,151))
    p.append('</g>')
    return svg(1000,218,"학습 파이프라인" if ko else "Training pipeline","Tokenizer, pretraining, supervised fine-tuning and evaluation.",'\n'.join(p))


def verify(ko):
    p=panel(1000,218,"03 / VERIFICATION","응답 내부 검증" if ko else "In-stream verification",
            "검증 경계에서 종료 또는 수정을 학습합니다." if ko else "The model learns to end or revise at a check boundary.")
    labels=([("초안 생성","인과적 토큰 생성"),("검증 경계","문맥 근거 재참조"),("종료 / 수정","다음 토큰으로 결정")] if ko else
            [("Draft","Causal generation"),("Check boundary","Reread context evidence"),("End / revise","Next-token decision")])
    for i,(t,s) in enumerate(labels):
        x=28+i*328
        p.extend(card(x,111,288,80,t,s,["#087F73","#6554B5","#A66A14"][i],["tokens","check","revise"][i]))
        if i<2:
            p.append(arrow(x+299,151))
    p.append('</g>')
    return svg(1000,218,"응답 내부 검증" if ko else "In-stream verification","A draft reaches a learned check boundary and may end or revise. Reliability remains unverified.",'\n'.join(p))


def memory(ko=False):
    p=panel(1000,218,"04 / RESOURCES","CPU 오프로딩" if ko else "CPU offload",
            "저용량 VRAM 설정 · 프로세스 1개 · 길이 512" if ko else "Low-VRAM preset · one process · sequence length 512")
    labels = ([("GPU","활성 연산"),("호스트 RAM","가중치 / 기울기 / 옵티마이저"),("저장 장치","데이터 / 체크포인트")] if ko else
              [("GPU","Active computation"),("Host RAM","Weights / gradients / optimizer"),("Storage","Datasets / checkpoints")])
    for (x,c),(t,s) in zip([(28,"#087F73"),(356,"#6554B5"),(684,"#A66A14")],labels):
        p.extend(card(x,111,288,80,t,s,c,["gpu","layers","disk"][(x-28)//328]))
    p.append(arrow(326,151)); p.append(arrow(654,151)); p.append('</g>')
    return svg(1000,218,"CPU offload","Low-VRAM training uses host RAM for offloaded state. Storage holds datasets and checkpoints.",'\n'.join(p))


def mixture(ko=False):
    # Aggregations of the default sft_mix in data/sources.yaml.
    groups = [
        ("대화" if ko else "Dialogue", 24000, "#087F73"),
        ("지시·글쓰기·번역" if ko else "Instructions / writing / translation", 34000, "#358FB5"),
        ("독해·추론" if ko else "Reading / reasoning", 46000, "#6554B5"),
        ("수학" if ko else "Math", 18000, "#A45B9D"),
        ("코드" if ko else "Code", 18000, "#B66A29"),
        ("검증" if ko else "Verification", 20000, "#A66A14"),
    ]
    p = panel(1000,258,"05 / DATA MIX","SFT 추출 구성" if ko else "SFT draw composition",
              "기본 계획 160,000회 · 반복 추출 포함" if ko else "Default plan · 160,000 draws including repeats")
    x=28
    for _,n,c in groups:
        width=944*n/160000
        p.append(f'<rect x="{x:.2f}" y="107" width="{width-2:.2f}" height="25" rx="4" fill="{c}"/>')
        x+=width
    for i,(label,n,c) in enumerate(groups):
        x=28+(i%3)*316
        y=166+(i//3)*45
        p.append(f'<rect x="{x}" y="{y-12}" width="12" height="12" rx="3" fill="{c}"/>')
        p.append(txt(x+20,y,label,15,"#172D40",700))
        p.append(txt(x+20,y+19,f"{n:,}  ·  {100*n/160000:g}%",13,"#486171"))
    p.append('</g>')
    return svg(1000,258,"SFT mixture","Default SFT draw counts grouped by task family, including repeated draws.",'\n'.join(p))


if __name__ == "__main__":
    for ko in (False, True):
        lang = "ko" if ko else "en"
        write(f"product.{lang}.svg",hero(ko))
        write("training.ko.svg" if ko else "training.svg",training(ko))
        write(f"verify-revise.{lang}.svg",verify(ko))
        write("model.ko.svg" if ko else "model.svg",model(ko))
        write("memory.ko.svg" if ko else "memory.svg",memory(ko))
        write(f"mixture.{lang}.svg",mixture(ko))
