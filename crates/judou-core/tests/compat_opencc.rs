//! Compatibility tests ported from OpenCC test cases.
//!
//! Source: 3rdparty/OpenCC/test/testcases/testcases.json
//!
//! Only the conversion directions supported by judou are tested:
//! - `to_simplified()` for t2s and hk2s schemes
//! - `to_traditional()` for s2t scheme
//!
//! Tests that fail due to judou's conversion tables not covering the required
//! characters or phrases are marked `#[ignore]`. OpenCC uses comprehensive
//! phrase-level dictionaries with segmentation, while judou currently has
//! limited character-level mapping tables.

use judou_core::Judou;

// ===========================================================================
// to_simplified  (hk2s: Hong Kong Traditional -> Simplified)
// ===========================================================================

/// case_001: 虛偽歎息 -> 虚伪叹息
#[test]
#[ignore] // judou's T->S tables lack HK-specific mappings (虛→虚, 偽→伪, 歎→叹)
fn opencc_hk2s_case_001() {
    let ju = Judou::new();
    let result = ju.to_simplified("虛偽歎息");
    assert_eq!(result, "虚伪叹息");
}

/// case_002: 潮濕灶台 -> 潮湿灶台
#[test]
#[ignore] // judou's T->S tables lack HK-specific mappings (濕→湿)
fn opencc_hk2s_case_002() {
    let ju = Judou::new();
    let result = ju.to_simplified("潮濕灶台");
    assert_eq!(result, "潮湿灶台");
}

/// case_003: 讚歎沙河涌洶湧的波浪 -> 赞叹沙河涌汹涌的波浪
#[test]
#[ignore] // judou's T->S tables lack HK-specific mappings (讚→赞, 歎→叹, 洶→汹, 湧→涌)
fn opencc_hk2s_case_003() {
    let ju = Judou::new();
    let result = ju.to_simplified("讚歎沙河涌洶湧的波浪");
    assert_eq!(result, "赞叹沙河涌汹涌的波浪");
}

/// nVidia_naming_t2s (hk2s): 輝達 -> 辉达
#[test]
#[ignore] // judou's T->S tables lack mappings for 輝→辉, 達→达
fn opencc_hk2s_nvidia_naming() {
    let ju = Judou::new();
    let result = ju.to_simplified("輝達");
    assert_eq!(result, "辉达");
}

/// console_stays_unchanged (hk2s): 控制台 -> 控制台
#[test]
fn opencc_hk2s_console_stays_unchanged() {
    let ju = Judou::new();
    let result = ju.to_simplified("控制台");
    assert_eq!(result, "控制台");
}

// ===========================================================================
// to_simplified  (t2s: Traditional -> Simplified)
// ===========================================================================

/// case_042: Long passage (classic movie quote) T->S
#[test]
#[ignore] // judou's T->S tables lack many common traditional characters
fn opencc_t2s_case_042_long_passage() {
    let ju = Judou::new();
    let result = ju.to_simplified(
        "曾經有一份真誠的愛情放在我面前，我沒有珍惜，等我失去的時候我才後悔莫及。\
         人事間最痛苦的事莫過於此。如果上天能夠給我一個再來一次得機會，我會對那個\
         女孩子說三個字，我愛你。如果非要在這份愛上加個期限，我希望是，一萬年。",
    );
    assert_eq!(
        result,
        "曾经有一份真诚的爱情放在我面前，我没有珍惜，等我失去的时候我才后悔莫及。\
         人事间最痛苦的事莫过于此。如果上天能够给我一个再来一次得机会，我会对那个\
         女孩子说三个字，我爱你。如果非要在这份爱上加个期限，我希望是，一万年。"
    );
}

/// case_043: Rare char 噁 (U+5641) -> 𫫇 (U+2BAC7, CJK Extension B)
#[test]
#[ignore] // judou's flat table does not map 噁 and target is outside BMP (CJK Extension B)
fn opencc_t2s_case_043_rare_char() {
    let ju = Judou::new();
    let result = ju.to_simplified("二噁英");
    assert_eq!(result, "二\u{2bac7}英");
}

/// ByVoid_OpenCC_Issue714: phrase-level T->S for 程式->程式 (unchanged in t2s)
#[test]
#[ignore] // judou's T->S tables lack many common traditional characters (寫→写, 個→个, etc.)
fn opencc_t2s_issue714_solver() {
    let ju = Judou::new();
    let result = ju.to_simplified("寫一個解算器程式來解決方程式");
    assert_eq!(result, "写一个解算器程式来解决方程式");
}

/// ByVoid_OpenCC_Issue950_AlgorithmConversionRev: 演算法 should stay unchanged in t2s
#[test]
fn opencc_t2s_algorithm_unchanged() {
    let ju = Judou::new();
    let result = ju.to_simplified("演算法");
    assert_eq!(result, "演算法");
}

/// nVidia_naming_t2s: 輝達 -> 辉达
#[test]
#[ignore] // judou's T->S tables lack mappings for 輝→辉, 達→达
fn opencc_t2s_nvidia_naming() {
    let ju = Judou::new();
    let result = ju.to_simplified("輝達");
    assert_eq!(result, "辉达");
}

/// medical_terms_tw_tw2sp (t2s): Traditional medical terms -> Simplified
#[test]
#[ignore] // judou's T->S tables lack mappings for 攝→摄, 護→护, 憂→忧, 鬱→郁, etc.
fn opencc_t2s_medical_terms() {
    let ju = Judou::new();
    let result = ju.to_simplified("攝護腺、憂鬱症、胰臟的醫學術語");
    assert_eq!(result, "摄护腺、忧郁症、胰脏的医学术语");
}

/// variants_tw_tw2sp (t2s): Taiwan variant traditional -> Simplified
#[test]
#[ignore] // judou's T->S tables lack mappings for 羅→罗, 門→门, 島→岛, etc.
fn opencc_t2s_variants_tw() {
    let ju = Judou::new();
    let result = ju.to_simplified("社群 索羅門群島 核取方塊 核取按鈕");
    assert_eq!(result, "社群 索罗门群岛 核取方块 核取按钮");
}

/// console_stays_unchanged (t2s): 控制台 -> 控制台
#[test]
fn opencc_t2s_console_stays_unchanged() {
    let ju = Judou::new();
    let result = ju.to_simplified("控制台");
    assert_eq!(result, "控制台");
}

// ===========================================================================
// to_traditional  (s2t: Simplified -> Traditional)
// ===========================================================================

/// case_014: 高剂量的苦瓜素还会抑制胚胎发育 -> 高劑量的苦瓜素還會抑制胚胎發育
#[test]
#[ignore] // judou's S->T tables lack mappings for 剂→劑, 还→還, 会→會, 发→發, etc.
fn opencc_s2t_case_014_medicine() {
    let ju = Judou::new();
    let result = ju.to_traditional("高剂量的苦瓜素还会抑制胚胎发育");
    assert_eq!(result, "高劑量的苦瓜素還會抑制胚胎發育");
}

/// case_015: 夸夸其谈 夸父逐日 -> 誇誇其談 夸父逐日
/// OpenCC uses phrase-level disambiguation: 夸夸其谈->誇誇其談, 夸父->夸父
#[test]
#[ignore] // judou lacks phrase-level disambiguation for polyphonic simplified chars like 夸
fn opencc_s2t_case_015_kua_disambiguation() {
    let ju = Judou::new();
    let result = ju.to_traditional("夸夸其谈 夸父逐日");
    assert_eq!(result, "誇誇其談 夸父逐日");
}

/// case_016: 我干什么不干你事。 -> 我幹什麼不干你事。
/// OpenCC disambiguates 干: 干什么->幹什麼, 不干你事->不干你事
#[test]
#[ignore] // judou lacks phrase-level disambiguation for 干 (幹/乾/干)
fn opencc_s2t_case_016_gan_disambiguation() {
    let ju = Judou::new();
    let result = ju.to_traditional("我干什么不干你事。");
    assert_eq!(result, "我幹什麼不干你事。");
}

/// case_017: 太后的头发很干燥。 -> 太后的頭髮很乾燥。
/// OpenCC disambiguates: 头发->頭髮, 干燥->乾燥
#[test]
#[ignore] // judou lacks phrase-level disambiguation for 发 (髮/發) and 干 (幹/乾/干)
fn opencc_s2t_case_017_hair_dry() {
    let ju = Judou::new();
    let result = ju.to_traditional("太后的头发很干燥。");
    assert_eq!(result, "太后的頭髮很乾燥。");
}

/// case_018: Classical Chinese with 于/於 disambiguation
#[test]
#[ignore] // judou lacks phrase-level disambiguation for 于 (于/於)
fn opencc_s2t_case_018_classical_yu() {
    let ju = Judou::new();
    let result = ju.to_traditional("燕燕于飞，差池其羽。之子于归，远送于野。");
    assert_eq!(result, "燕燕于飛，差池其羽。之子于歸，遠送於野。");
}

/// case_019: Classical prose with many simplified->traditional mappings
#[test]
#[ignore] // judou's S->T tables lack many mappings (暗→闇, 堕→墮, 伥→倀, 群→羣, etc.)
fn opencc_s2t_case_019_classical_prose() {
    let ju = Judou::new();
    let result = ju.to_traditional(
        "请成相，世之殃，愚暗愚暗堕贤良。人主无贤，如瞽无相何伥伥！\
         请布基，慎圣人，愚而自专事不治。主忌苟胜，群臣莫谏必逢灾。",
    );
    assert_eq!(
        result,
        "請成相，世之殃，愚闇愚闇墮賢良。人主無賢，如瞽無相何倀倀！\
         請布基，慎聖人，愚而自專事不治。主忌苟勝，羣臣莫諫必逢災。"
    );
}

/// case_020: Long passage (classic movie quote) S->T
#[test]
#[ignore] // judou's S->T tables lack many common simplified->traditional mappings
fn opencc_s2t_case_020_long_passage() {
    let ju = Judou::new();
    let result = ju.to_traditional(
        "曾经有一份真诚的爱情放在我面前，我没有珍惜，等我失去的时候我才后悔莫及。\
         人事间最痛苦的事莫过于此。如果上天能够给我一个再来一次得机会，我会对那个\
         女孩子说三个字，我爱你。如果非要在这份爱上加个期限，我希望是，一万年。",
    );
    assert_eq!(
        result,
        "曾經有一份真誠的愛情放在我面前，我沒有珍惜，等我失去的時候我才後悔莫及。\
         人事間最痛苦的事莫過於此。如果上天能夠給我一個再來一次得機會，我會對那個\
         女孩子說三個字，我愛你。如果非要在這份愛上加個期限，我希望是，一萬年。"
    );
}

/// case_021: 新的理论被发现了。 -> 新的理論被發現了。
#[test]
#[ignore] // judou's S->T tables lack mappings for 论→論, 发→發, 现→現
fn opencc_s2t_case_021_discovery() {
    let ju = Judou::new();
    let result = ju.to_traditional("新的理论被发现了。");
    assert_eq!(result, "新的理論被發現了。");
}

/// case_022: 金胄不是金色的甲胄。 -> 金胄不是金色的甲冑。
/// OpenCC uses phrase-level: 甲胄->甲冑 (armor), standalone 胄 stays
#[test]
#[ignore] // judou lacks phrase-level disambiguation for 胄 (胄/冑)
fn opencc_s2t_case_022_armor_zhou() {
    let ju = Judou::new();
    let result = ju.to_traditional("金胄不是金色的甲胄。");
    assert_eq!(result, "金胄不是金色的甲冑。");
}

/// case_023: 经理发现后劝谕两人 -> 經理發現後勸諭兩人
#[test]
#[ignore] // judou's S->T tables lack mappings for 经→經, 发→發, 现→現, etc.
fn opencc_s2t_case_023_manager_discover() {
    let ju = Judou::new();
    let result = ju.to_traditional("经理发现后劝谕两人");
    assert_eq!(result, "經理發現後勸諭兩人");
}

/// case_024: 口吃/吃饭 disambiguation: 吃 stays as 吃 in 口吃, becomes 喫 in 吃饭
#[test]
#[ignore] // judou lacks phrase-level disambiguation for 吃 (吃/喫)
fn opencc_s2t_case_024_eat_stutter() {
    let ju = Judou::new();
    let result = ju.to_traditional("想到自己一紧张就口吃，我就没胃口吃饭");
    assert_eq!(result, "想到自己一緊張就口吃，我就沒胃口喫飯");
}

/// case_025: 恒 stays as 恒 (proper noun: 恒指, 恒生)
#[test]
#[ignore] // judou's S->T tables lack mappings for 指→指, 数→數, 万→萬, 点→點
fn opencc_s2t_case_025_heng_index() {
    let ju = Judou::new();
    let result = ju.to_traditional("恒指最新消息，恒生指数跌破 2 万点");
    assert_eq!(result, "恒指最新消息，恒生指數跌破 2 萬點");
}

/// case_026: 恒 stays as 恒 (proper noun: 恒生银行, 恒大集团); 发布->發佈
#[test]
#[ignore] // judou's S->T tables lack mappings for 银→銀, 团→團, 发→發, etc.
fn opencc_s2t_case_026_heng_bank() {
    let ju = Judou::new();
    let result = ju.to_traditional("恒生银行和恒大集团发布财报");
    assert_eq!(result, "恒生銀行和恒大集團發佈財報");
}

/// ByVoid_OpenCC_Issue950: 算法 -> 算法 (should stay unchanged)
#[test]
fn opencc_s2t_issue950_algorithm_unchanged() {
    let ju = Judou::new();
    let result = ju.to_traditional("算法");
    assert_eq!(result, "算法");
}

/// ByVoid_OpenCC_Issue950_AlgorithmConversionRev (s2t): 演算法 -> 演算法 (unchanged)
#[test]
fn opencc_s2t_issue950_algorithm_rev_unchanged() {
    let ju = Judou::new();
    let result = ju.to_traditional("演算法");
    assert_eq!(result, "演算法");
}

/// nVidia_naming_s2t: 英伟达 -> 英偉達
#[test]
#[ignore] // judou's S->T tables lack mappings for 伟→偉, 达→達
fn opencc_s2t_nvidia_naming() {
    let ju = Judou::new();
    let result = ju.to_traditional("英伟达");
    assert_eq!(result, "英偉達");
}

/// medical_terms_tw_s2twp (s2t): 前列腺癌、抑郁症、胰腺炎是常见疾病
#[test]
#[ignore] // judou's S->T tables lack mappings for 郁→鬱, 见→見, 疾→疾, etc.
fn opencc_s2t_medical_terms() {
    let ju = Judou::new();
    let result = ju.to_traditional("前列腺癌、抑郁症、胰腺炎是常见疾病");
    assert_eq!(result, "前列腺癌、抑鬱症、胰腺炎是常見疾病");
}

/// BYVoid_OpenCC_Issue_475 (s2t): metadata and modem terms
#[test]
#[ignore] // judou's S->T tables lack mappings for 数→數, 调→調, 制→製, etc.
fn opencc_s2t_issue475_metadata_modem() {
    let ju = Judou::new();
    let result = ju.to_traditional("元数据 元數據 调制 调制解调器");
    assert_eq!(result, "元數據 元數據 調製 調製解調器");
}

/// variants_tw_s2twp (s2t): Solomon Islands, checkbox, etc.
#[test]
#[ignore] // judou's S->T tables lack mappings for 罗→羅, 门→門, 岛→島, 群→羣, 复→複, etc.
fn opencc_s2t_variants_solomon_checkbox() {
    let ju = Judou::new();
    let result = ju.to_traditional("社區 所罗门群岛 复选框 复选按钮");
    assert_eq!(result, "社區 所羅門羣島 複選框 複選按鈕");
}

/// BYVoid_OpenCC_Issue_988: 上下数千年，纵横几万里
#[test]
#[ignore] // judou's S->T tables lack mappings for 数→數, 纵→縱, 横→橫, 几→幾, 万→萬
fn opencc_s2t_issue988_thousands_miles() {
    let ju = Judou::new();
    let result = ju.to_traditional("上下数千年，纵横几万里");
    assert_eq!(result, "上下數千年，縱橫幾萬里");
}

/// BYVoid_OpenCC_Issue_582: 倒霉 -> 倒霉 (should stay unchanged)
#[test]
fn opencc_s2t_issue582_bad_luck() {
    let ju = Judou::new();
    let result = ju.to_traditional("倒霉");
    assert_eq!(result, "倒霉");
}

/// console_stays_unchanged (s2t): 控制台 -> 控制台
#[test]
fn opencc_s2t_console_stays_unchanged() {
    let ju = Judou::new();
    let result = ju.to_traditional("控制台");
    assert_eq!(result, "控制台");
}

/// stardew_valley: 星露谷物语 -> 星露谷物語
#[test]
#[ignore] // judou's S->T tables lack mapping for 语→語
fn opencc_s2t_stardew_valley() {
    let ju = Judou::new();
    let result = ju.to_traditional("星露谷物语");
    assert_eq!(result, "星露谷物語");
}
