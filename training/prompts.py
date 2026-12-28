"""L016 prompt suites: development benchmark + diverse bilingual alignment corpus."""

from __future__ import annotations

import random
from typing import Any

# Development suite (8 scenes covering 4 axes).
# NEVER used in connector fitting, validation, or director-pair generation.
TEST_SCENES: list[dict[str, str]] = [
    {
        "id": "S01_en_baseline",
        "axis": "baseline_en",
        "prompt": (
            "A red steam train crosses a stone arch bridge over a misty valley, "
            "wide aerial tracking shot, golden hour light."
        ),
    },
    {
        "id": "S02_zh_baseline",
        "axis": "baseline_zh",
        "prompt": (
            "一只橘猫在阳光洒满的木桌旁慢慢伸懒腰，毛发在逆光中泛起金边，浅景深微距特写。"
        ),
    },
    {
        "id": "S03_causal_spill",
        "axis": "causal_binding",
        "prompt": (
            "一只白色小猫不小心用爪子把桌边装着橙汁的透明玻璃杯推倒，"
            "橙汁洒在深色木桌上，小猫受惊立刻向后跳开。"
        ),
    },
    {
        "id": "S04_dual_binding",
        "axis": "spatial_color_binding",
        "prompt": (
            "On the left, a robot wearing a blue scarf pours hot coffee into a white mug; "
            "on the right, a woman in a yellow raincoat watches through a rain-streaked glass window."
        ),
    },
    {
        "id": "S05_zh_idiom",
        "axis": "zh_poetic_idiom",
        "prompt": (
            "孤舟蓑笠翁，独钓寒江雪。电影级水墨写实风格，鹅毛大雪缓缓飘落，江面薄雾缭绕，缓慢拉远镜头。"
        ),
    },
    {
        "id": "S06_zh_narrative",
        "axis": "zh_multi_step_narrative",
        "prompt": (
            "下班暴雨夜，霓虹闪烁的东京小巷里，穿酒红色风衣的年轻人收起黑伞，"
            "推开一家散发暖黄灯光的旧书店木门走了进去。"
        ),
    },
    {
        "id": "S07_counterfactual",
        "axis": "counterfactual_composition",
        "prompt": (
            "A tiny origami paper boat sails across a steaming cup of matcha latte "
            "while miniature paper cranes flap their wings and circle above the foam, macro stop-motion cinema."
        ),
    },
    {
        "id": "S08_storyboard_shift",
        "axis": "storyboard_camera_shift",
        "prompt": (
            "镜头先特写一枚生锈的铜钥匙从老人颤抖的手中滑落，慢动作坠向铺满落叶的石板路，"
            "随后镜头顺着落地瞬间微微上摇，露出背后雾气弥漫的古老铁门。"
        ),
    },
]

# Fixed director system instruction used when Qwen4 acts as Visual Cortex (Drama-style).
DIRECTOR_PREFIX_DIRECT = (
    "Visual scene encoder mode. Understand every subject, spatial position, color binding, "
    "physical cause-and-effect, camera movement, and lighting detail in the following video prompt:\n"
)

DIRECTOR_REWRITE_SYSTEM = (
    "You are a master film director for a text-to-video diffusion engine. "
    "Expand the user's video instruction into one concrete, dense, vivid cinematic shot description "
    "(45-85 words, English). Preserve exact subject counts, left/right spatial layout, color bindings, "
    "physical cause-and-effect sequence, lighting, textures, and camera movement. "
    "Output ONLY the shot description, no preamble or markdown."
)


def build_synthetic_bilingual_corpus(seed: int = 20261225) -> dict[str, list[dict[str, Any]]]:
    """Generate ~1,800 diverse synthetic English + Chinese visual prompts (disjoint from TEST_SCENES)."""
    rng = random.Random(seed)

    en_subjects = [
        "a weathered fisherman in an olive jacket",
        "a golden retriever puppy",
        "a young violinist in a charcoal coat",
        "an elderly ceramicist with clay-stained hands",
        "a sleek silver bullet train",
        "a vintage emerald bicycle",
        "a curious red fox",
        "a street dancer wearing headphones",
        "a translucent jellyfish glowing pale cyan",
        "a wooden sailboat with patched white sails",
        "a bronze clockwork owl",
        "a cyclist in a crimson jersey",
        "a pastry chef dusting flour",
        "a lone astronaut holding a lantern",
        "a flock of starlings",
        "a glassblower shaping molten amber glass",
        "a black Labrador splashing",
        "a botanist examining a fern",
        "a vintage yellow tram",
        "a mountain goat balancing carefully",
        "a calligrapher dipping a bamboo brush",
        "two children flying a diamond kite",
        "a blacksmith hammering glowing steel",
        "a hummingbird hovering mid-air",
        "a snowy owl gliding silently",
        "a chef tossing vegetables in a flaming wok",
        "a diver drifting beside coral reefs",
        "a wooden carousel spinning gently",
        "a carpenter planing cedar wood",
        "a hiker adjusting a backpack",
    ]
    en_actions = [
        "moves slowly across",
        "pauses to inspect a glowing detail beside",
        "leaps gracefully over",
        "pours clear water onto",
        "walks steadily along",
        "turns toward the camera in front of",
        "releases drifting sparks above",
        "balances delicately on",
        "glides smoothly past",
        "brushes fallen dust from",
        "races swiftly through",
        "sits quietly watching rain near",
    ]
    en_settings = [
        "a sunlit cobblestone square after rainfall",
        "a misty pine forest at dawn",
        "a quiet harbor lined with moored boats",
        "a dusty workshop filled with hanging brass tools",
        "a windswept coastal cliff under dramatic clouds",
        "a narrow Venetian canal reflecting warm lanterns",
        "a sunlit greenhouse packed with tropical orchids",
        "a snow-dusted mountain pass at twilight",
        "a bustling night market glowing with paper lamps",
        "a tranquil bamboo grove swaying in the breeze",
        "a sunlit desert dune rippled by wind",
        "a grand library with towering oak shelves",
        "a misty alpine lake like a mirror",
        "a modern subway platform with streaking lights",
    ]
    en_cameras = [
        "slow dolly-in shot, shallow depth of field, 35mm film grain",
        "wide sweeping drone tracking shot, crisp natural daylight",
        "low-angle tracking shot, dramatic rim lighting, cinematic color grading",
        "handheld medium close-up, soft overcast diffused light",
        "ultra slow motion macro shot, sparkling specular highlights",
        "locked tripod wide shot, deep atmospheric haze, moody blue hour",
        "smooth Steadicam orbit around the subject, warm sunset glow",
        "top-down bird's-eye view, sharp shadows, high contrast",
        "gentle pan from left to right, golden morning sunbeams",
        "rack focus from foreground raindrops to background silhouette",
    ]

    zh_subjects = [
        "一位身穿深蓝棉袄的老木匠",
        "一只敏捷的雪白银狐",
        "一列银灰色高速列车",
        "一位手捧青花瓷碗的茶艺师",
        "两只羽毛鲜艳的翠鸟",
        "一名背着帆布画板的年轻画家",
        "一艘挂着红灯笼的乌篷船",
        "一群在晚霞中盘旋的白鸽",
        "一位正在吹奏竹笛的白衣乐手",
        "一只毛茸茸的棕色柴犬",
        "一名踩着滑板穿行街头的少年",
        "一位在灶台前翻炒菜肴的厨师",
        "一匹深棕色骏马",
        "一盏随风轻轻摇曳的纸灯笼",
        "一位在庭院里修剪盆景的园丁",
        "一只在荷叶上停留的翠绿青蛙",
        "一辆复古墨绿色有轨电车",
        "一位撑着油纸伞漫步的女子",
        "一只展翅滑翔的金雕",
        "一位在案头研墨写字的书法家",
    ]
    zh_actions = [
        "缓步穿过",
        "专注地停留在",
        "轻盈地跃过",
        "迎着微风驶过",
        "小心翼翼地端起器皿走在",
        "顺着石阶快步跑过",
        "静静凝视着倒影站在",
        "扬起细密水花冲过",
        "在光影斑驳中缓缓转身面对镜头，背景是",
        "挥动衣袖带起阵阵花瓣落向",
    ]
    zh_settings = [
        "晨雾笼罩的江南水乡青石桥",
        "落日余晖洒满的秋日银杏大道",
        "灯火璀璨的重庆山城立体阶梯",
        "细雨绵绵的京都古朴木屋巷口",
        "阳光透过天窗照进的古老陶艺工坊",
        "积雪覆盖的东北白桦林小径",
        "波光粼粼的青海高原湛蓝湖畔",
        "竹影婆娑的幽静山谷茶园",
        "霓虹倒映在湿漉漉沥青路面的现代繁华夜市",
        "沙丘连绵起伏的金色敦煌戈壁",
        "满墙爬山虎的复古红砖校园走廊",
        "晚风轻拂的海边白色灯塔栈道",
    ]
    zh_cameras = [
        "缓慢推进的特写镜头，浅景深虚化背景，暖色调电影光影",
        "航拍广角跟随镜头，通透自然日光，空气透视清晰",
        "低机位平摇跟随，逆光勾勒轮廓光，胶片质感",
        "升格慢动作微距拍摄，水珠与微尘纤毫毕现",
        "固定机位中景构图，柔和散射阴天光，色彩克制高级",
        "环绕运镜缓缓旋转，黄昏冷暖光影交织",
        "镜头由近及远缓慢拉升，展现宏大环境氛围",
        "前景虚化移焦至主体双眸，层次丰富的戏剧布光",
    ]

    # Spatial + multi-subject binding & physical causal patterns (strictly distinct from S03/S04/S07/S08)
    left_items = [
        ("a boy in a green sweater", "a ceramic teapot", "a brass telescope", "a husky dog", "a violinist in white"),
        ("左侧穿绿色毛衣的男孩", "左侧一把红泥茶壶", "左侧一架黄铜望远镜", "左侧一只哈士奇", "左侧穿白衬衫的小提琴手"),
    ]
    right_items = [
        ("a girl holding a purple balloon", "a stack of leather books", "a glowing lava lamp", "a grey parrot on a perch", "a painter mixing cobalt paint"),
        ("右侧手拿紫色气球的女孩", "右侧一摞皮面旧书", "右侧一盏暖橙台灯", "右侧栖在木架上的灰鹦鹉", "右侧调配群青颜料的画师"),
    ]
    causal_en = [
        "A gust of wind slams a wooden shutter open, scattering dried petals across a sunlit windowsill.",
        "A child drops a glass marble onto a tiled floor; it bounces twice and rolls under an oak chair.",
        "Warm sunlight melts a tall icicle hanging from a cottage roof, sending bright droplets splashing onto mossy stones.",
        "A cyclist brakes sharply on wet gravel, kicking up a spray of pebbles as autumn leaves swirl behind the wheel.",
        "A baker slices into a crusty sourdough loaf, releasing a curl of white steam into a shaft of morning light.",
        "A pebble hits the calm surface of a forest pond, sending concentric ripples outward that distort the reflection of green pines.",
        "A gust of mountain wind lifts a red silk scarf off a stone bench and carries it tumbling over wild grass.",
        "Hot water pours into a clear teapot containing coiled green tea leaves, causing the leaves to unfurl and dance upward.",
        "A heavy raindrop strikes a lotus leaf, coalescing with smaller beads before rolling off the curved edge into dark water.",
        "A domino tile tips forward on a polished desk, triggering a curving cascade of brightly colored tiles.",
        "A candle flame flickers violently as a door opens, sending a thin ribbon of gray smoke curling toward the ceiling.",
        "A seagull swoops down to snatch a breadcrumb from a pier railing, scattering nearby pigeons into the bright sky.",
    ]
    causal_zh = [
        "一阵急风猛地吹开木窗，把窗台上的干花瓣卷起吹散在阳光洒满的房间里。",
        "一颗玻璃弹珠从木桌边缘滚落砸在地砖上，弹起两次后滚进了藤椅下方。",
        "午后暖阳融化屋檐下晶莹的冰棱，水滴接连落下，在青苔石阶上溅起细小水花。",
        "沸水缓缓注入透明玻璃壶中，紧卷的碧绿茶叶在热流中翻滚舒展，茶汤渐渐染上清亮浅绿。",
        "一颗小石子落入静谧的山林池塘，荡起一圈圈清晰涟漪，将水面上的松树倒影轻轻揉碎。",
        "厨师一勺热油浇在翠绿葱花上，瞬间腾起白色油烟与细密气泡，厨房灯光柔和温暖。",
        "海风吹过海滩，把孩子手中的蓝色纸风车吹得飞速旋转，细沙顺着木栈道轻轻飘起。",
        "一滴雨水坠落在翠绿荷叶中心，滚落时沿途吞并细小水珠，最终从叶尖滑入深色池水。",
        "一排彩色木质多米诺骨牌被指尖轻推倒下，顺着弧线接连倾倒，镜头贴近桌面快速跟拍。",
        "推开老宅木门的瞬间，穿堂风吹灭了桌上的细白蜡烛，一缕灰白色青烟袅袅盘旋上升。",
        "铁匠将烧得通红的铁胚浸入冷水木桶，瞬间爆发出滚滚白色蒸汽，火星在昏暗工坊里闪烁。",
        "微风拂过金色麦田，麦浪层层起伏涌向远方地平线，几只麻雀受惊从麦穗间振翅飞起。",
    ]

    # Director pairs (concise/hard/poetic/causal instruction -> rich concrete visual shot)
    # Disjoint from S01-S08; teaches the Connector to lift Qwen4 director state directly into Wan2.2's rich space.
    director_pairs: list[tuple[str, str]] = [
        (
            "春风又绿江南岸",
            "Wide cinematic aerial tracking shot over a lush southern Chinese riverside town in early spring, fresh bright green willow branches swaying gently in a warm breeze along stone embankments, wooden boats gliding on emerald canal water under soft golden morning sunlight.",
        ),
        (
            "大漠孤烟直，长河落日圆",
            "Epic wide-angle cinematic shot of a vast golden desert at sunset, a single thin straight column of white smoke rising vertically into a clear amber sky beside a winding wide river reflecting a huge perfectly round glowing orange sun on the horizon.",
        ),
        (
            "小荷才露尖尖角，早有蜻蜓立上头",
            "Ultra-sharp macro nature shot of a tranquil pond at sunrise, a freshly unfurling curled pink-and-green lotus bud barely emerging above still dark water, with a delicate iridescent blue dragonfly perched motionless on its pointed tip, warm morning mist in soft bokeh.",
        ),
        (
            "暴雨前的宁静海面，渔船加紧返航",
            "Dramatic wide seascape before a summer thunderstorm, towering dark slate-blue storm clouds rolling over a glassy eerie calm ocean, a small weathered blue-and-white wooden fishing boat cutting white foam wakes as it speeds back toward a dimly lit stone harbor.",
        ),
        (
            "厨房里水烧开了，蒸汽顶得壶盖咔嗒作响",
            "Close-up cinematic shot of a brushed stainless-steel kettle sitting on a glowing blue gas burner in a warm cozy kitchen, thick white steam jetting out of the spout while the metal lid rattles and jiggles visibly from boiling pressure, shallow depth of field.",
        ),
        (
            "老式机械打字机正在快速敲击出一行字",
            "Macro side-angle close-up of a vintage matte-black mechanical typewriter on an oak desk, metal typebars snapping rapidly forward to strike crisp black ink letters onto cream paper as the carriage shifts steadily left under warm desk-lamp light.",
        ),
        (
            "小狗追着滚下山坡的红球跑，结果滑倒在草地里打了个滚",
            "Dynamic low-angle tracking shot in a sunlit green park: a bright red rubber ball bounces down a grassy slope while an energetic golden puppy sprints after it, loses footing on the soft grass, tumbles into a playful somersault, and pops back up wagging its tail.",
        ),
        (
            "A tired chef drops a wooden spoon into simmering tomato soup, splashing red droplets onto his white apron.",
            "Medium close-up in a bustling warm-lit restaurant kitchen: a weary chef in a crisp white apron accidentally lets a wooden spoon slip into a bubbling copper pot of rich red tomato soup, sending bright red droplets splashing upward onto the white fabric as steam rises.",
        ),
        (
            "Two magnets slide closer on a glass table and suddenly snap together.",
            "Clean macro tabletop shot on a sunlit transparent glass desk: two brushed metallic silver neodymium magnets inch toward each other across the smooth surface, suddenly accelerate from magnetic attraction, and snap together with a crisp impact vibration.",
        ),
        (
            "A paper airplane glides out of a classroom window into bright afternoon clouds.",
            "Continuous smooth tracking camera following a crisp white folded paper airplane launched from an open sunlit wooden classroom window, catching an updraft as it glides smoothly outward above leafy treetops against puffy afternoon clouds and a bright blue sky.",
        ),
        (
            "深夜便利店温暖的灯光照亮下雪的街道，一个骑手推门取餐",
            "Cinematic night street shot during gentle snowfall: warm bright fluorescent light spills from a corner convenience store window onto snow-dusted asphalt, illuminating swirling snowflakes as a delivery rider in a dark helmet pushes open the glass door to step inside.",
        ),
        (
            "清晨的第一缕阳光照进布满灰尘的阁楼，尘埃在光柱中缓缓漂浮",
            "Atmospheric locked-off interior shot of a quiet rustic wooden attic at dawn: a sharp diagonal shaft of golden morning sunlight pierces through a small dusty gable window, illuminating thousands of tiny dust motes drifting lazily through the glowing beam.",
        ),
        (
            "Left side: a silver kettle boiling on a stove; right side: a blue ceramic bowl filled with fresh green limes.",
            "Balanced wide tabletop composition in crisp kitchen daylight: on the left side, a polished silver kettle releases steady wisps of white steam on a dark stove burner; on the right side, a glossy cobalt-blue ceramic bowl overflows with bright green fresh limes on a pale marble counter.",
        ),
        (
            "左边是一个穿着红色卫衣的小孩在堆沙堡，右边是一只白色的海鸥在浅滩踱步",
            "Wide sunlit beach composition with steady tripod camera: on the left side, a young child wearing a bright red hoodie kneels shaping a wet sandcastle with a plastic shovel; on the right side, a white seagull walks calmly along glistening shallow ocean waves.",
        ),
        (
            "镜头先特写一枚冰块掉进琥珀色冰茶里溅起水花，然后拉远展示整张夏日阳台木桌",
            "Fluid single-take shot starting in ultra-sharp macro close-up as a clear ice cube splashes into a tall glass of glowing amber iced tea with rising bubbles, followed by a smooth backward pull-out revealing the full sunlit wooden balcony table overlooking a blue summer sea.",
        ),
        (
            "烟花在漆黑的湖面上空炸开，绚丽倒影在水波中碎成金色光点",
            "Wide cinematic night shot over a calm dark mountain lake: brilliant golden and crimson fireworks burst high in the velvet black sky, trailing sparkling embers downward while shimmering liquid reflections shatter into glittering golden speckles across gentle ripples.",
        ),
    ]

    items: list[dict[str, Any]] = []
    seen = set()

    def add_item(prompt: str, target_prompt: str, mode: str, lang: str) -> None:
        key = (prompt, target_prompt, mode)
        if key in seen:
            return
        seen.add(key)
        items.append({
            "prompt": prompt,
            "target_prompt": target_prompt,
            "mode": mode,  # "direct" or "director"
            "lang": lang,
        })

    # 1. Direct English visual prompts (~850)
    for _ in range(850):
        s = rng.choice(en_subjects)
        a = rng.choice(en_actions)
        loc = rng.choice(en_settings)
        cam = rng.choice(en_cameras)
        p = f"{s.capitalize()} {a} {loc}, {cam}."
        add_item(p, p, "direct", "en")

    # 2. Direct Chinese visual prompts (~650)
    for _ in range(650):
        s = rng.choice(zh_subjects)
        a = rng.choice(zh_actions)
        loc = rng.choice(zh_settings)
        cam = rng.choice(zh_cameras)
        p = f"{s}{a}{loc}，{cam}。"
        add_item(p, p, "direct", "zh")

    # 3. Spatial dual-binding prompts (EN + ZH, ~200)
    for _ in range(100):
        l = rng.choice(left_items[0])
        r = rng.choice(right_items[0])
        loc = rng.choice(en_settings)
        cam = rng.choice(en_cameras)
        p = f"On the left, {l}; on the right, {r}, set in {loc}, {cam}."
        add_item(p, p, "direct", "en")
    for _ in range(100):
        l = rng.choice(left_items[1])
        r = rng.choice(right_items[1])
        loc = rng.choice(zh_settings)
        cam = rng.choice(zh_cameras)
        p = f"{l}，{r}，背景是{loc}，{cam}。"
        add_item(p, p, "direct", "zh")

    # 4. Causal visual prompts
    for p in causal_en:
        add_item(p, p, "direct", "en")
    for p in causal_zh:
        add_item(p, p, "direct", "zh")

    # 5. Handcrafted director pairs (hard prompt -> rich shot target)
    for src, dst in director_pairs:
        add_item(src, dst, "director", "zh" if any("\u4e00" <= c <= "\u9fff" for c in src) else "en")
        # Also align direct rich shot itself so the rich vocabulary is grounded
        add_item(dst, dst, "direct", "en")

    # 6. Null / negative prompts (critical for CFG uncond branch!)
    neg_prompts = [
        "",
        "blurry, low quality, distorted, flickering, static image",
        "模糊，低画质，变形，闪烁，静止画面",
        "worst quality, jpeg artifacts, watermark, text overlay",
    ]
    for np_str in neg_prompts:
        add_item(np_str, np_str, "direct", "null")

    rng.shuffle(items)
    # Reserve 128 clean validation prompts (disjoint from train & TEST_SCENES)
    val = [x for x in items if x["lang"] != "null"][:128]
    val_set = {(x["prompt"], x["target_prompt"], x["mode"]) for x in val}
    train = [x for x in items if (x["prompt"], x["target_prompt"], x["mode"]) not in val_set]
    return {"train": train, "val": val, "test": TEST_SCENES}
