import { FullSlug, resolveRelative } from "../util/path"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"

type Frontmatter = Record<string, unknown>

type PaperInfo = {
  slug: FullSlug
  title: string
  method: string
  venue: string
  year: string
  category: string
  created: number
}

type CategoryInfo = {
  name: string
  count: number
  mocSlug?: FullSlug
}

const CATEGORY_KEYWORDS: Record<string, string> = {
  图像分割: "UNet · Transformer · Mamba · SAM",
  多模态: "VLM · CLIP · 报告生成",
  无监督: "弱监督 · 知识抽取",
  目标检测: "YOLO · 脑肿瘤",
  生存预测: "多模态注意力融合",
  即插即用模块: "卷积 · 损失函数",
}

const FEATURED: { slug: FullSlug; takeaway: string }[] = [
  {
    slug: "Papers/多模态/Qwen2.5-VL原理" as FullSlug,
    takeaway: "源码级拆解数据处理、动态分辨率视觉编码器与 LM Decoder，重点看 MRoPE、窗口注意力与 patch 合并。",
  },
  {
    slug: "Papers/多模态/Qwen3-VL原理" as FullSlug,
    takeaway: "对照 Qwen2.5-VL 拆解 Interleaved MRoPE、DeepStack、显式视频时间戳与 SigLIP-2 视觉编码器。",
  },
  {
    slug: "Papers/无监督/Leveraging-large-language-and-vision-modelsfor-knowledge-extraction-from-large-scaleimage–text-colonoscopy-records" as FullSlug,
    takeaway: "EndoKED：用 LLM 从报告抽取弱标签、SAM 蒸馏像素级分割，基于约百万张图文结肠镜记录预训练。",
  },
]

function toText(value: unknown): string {
  if (typeof value === "string" || typeof value === "number") return String(value).trim()
  return ""
}

const Home: QuartzComponent = ({ fileData, allFiles }: QuartzComponentProps) => {
  if (fileData.slug !== "index") return null

  const papers: PaperInfo[] = []
  const categories = new Map<string, CategoryInfo>()
  let conceptCount = 0
  let conceptMocSlug: FullSlug | undefined

  for (const file of allFiles) {
    const slug = file.slug
    if (!slug || !slug.startsWith("Papers/")) continue
    const parts = slug.split("/")
    if (!file.frontmatter) continue
    const fm = file.frontmatter as Frontmatter

    if (slug.startsWith("Papers/_概念/")) {
      if (parts.length === 3 && fm.generated_by) conceptMocSlug = slug
      else if (parts.length >= 3 && !fm.generated_by) conceptCount += 1
      continue
    }

    if (parts.length < 3) continue
    const category = parts[1]
    if (category === "assets") continue

    let info = categories.get(category)
    if (!info) {
      info = { name: category, count: 0 }
      categories.set(category, info)
    }

    if (fm.generated_by) {
      if (parts.length === 3) info.mocSlug = slug
      continue
    }

    info.count += 1
    const authors = Array.isArray(fm.authors) ? fm.authors : [fm.authors]
    const venue = toText(fm.venue) || toText(fm.来源)
    const year = toText(fm.year) || toText(fm.年份)
    const hasPaperMeta =
      authors.some((a) => toText(a)) || venue || year || toText(fm.method_name) || toText(fm.机构)
    if (hasPaperMeta) {
      const rawCreated = toText(fm.created) || toText(fm.Date)
      const parsed = rawCreated ? Date.parse(rawCreated) : NaN
      papers.push({
        slug,
        title: toText(fm.title) || slug.split("/").at(-1) || "",
        method: toText(fm.method_name),
        venue,
        year,
        category,
        created: Number.isNaN(parsed)
          ? file.dates?.created
            ? new Date(file.dates.created).getTime()
            : 0
          : parsed,
      })
    }
  }

  const sortedCategories = [...categories.values()].sort((a, b) => b.count - a.count)
  const recent = [...papers].sort((a, b) => b.created - a.created).slice(0, 8)
  const featured = FEATURED.map((item) => ({
    takeaway: item.takeaway,
    paper: papers.find((p) => p.slug === item.slug),
  })).filter((item): item is { takeaway: string; paper: PaperInfo } => item.paper !== undefined)
  const currentSlug = fileData.slug!

  return (
    <div class="home">
      <div class="home-hero">
        <p class="home-kicker">RESEARCH NOTES</p>
        <h1 class="home-title">CodeCat's 科研笔记</h1>
        <p class="home-lede">医学影像论文精读、方法梳理与概念沉淀</p>
        <div class="home-stats">
          <span class="home-stat">
            <strong class="home-stat-num">{papers.length}</strong>
            <span class="home-stat-label">篇论文精读</span>
          </span>
          <span class="home-stat">
            <strong class="home-stat-num">{conceptCount}</strong>
            <span class="home-stat-label">篇概念笔记</span>
          </span>
          <span class="home-stat">
            <strong class="home-stat-num">
              {String(sortedCategories.length).padStart(2, "0")}
            </strong>
            <span class="home-stat-label">个研究方向</span>
          </span>
        </div>
      </div>

      <section class="home-section">
        <h2 class="home-section-title">研究方向</h2>
        <div class="home-grid">
          {sortedCategories.map((cat) => (
            <a
              class="home-card"
              href={
                cat.mocSlug
                  ? resolveRelative(currentSlug, cat.mocSlug)
                  : resolveRelative(currentSlug, `Papers/${cat.name}/` as FullSlug)
              }
            >
              <span class="home-card-title">{cat.name}</span>
              <span class="home-card-count">{cat.count} 篇笔记</span>
              {CATEGORY_KEYWORDS[cat.name] && (
                <span class="home-card-keywords">{CATEGORY_KEYWORDS[cat.name]}</span>
              )}
            </a>
          ))}
        </div>
      </section>

      {featured.length > 0 && (
        <section class="home-section">
          <h2 class="home-section-title">精选精读</h2>
          <div class="home-featured">
            {featured.map(({ paper, takeaway }) => (
              <a class="featured-card" href={resolveRelative(currentSlug, paper.slug)}>
                <span class="featured-meta">
                  {[paper.venue, paper.year].filter(Boolean).join(" · ") || paper.category}
                </span>
                <span class="featured-title">{paper.title}</span>
                <span class="featured-takeaway">{takeaway}</span>
              </a>
            ))}
          </div>
        </section>
      )}

      {recent.length > 0 && (
        <section class="home-section">
          <h2 class="home-section-title">最近整理</h2>
          <ul class="home-recent">
            {recent.map((paper) => (
              <li class="home-paper">
                <a class="home-paper-link" href={resolveRelative(currentSlug, paper.slug)}>
                  {paper.title}
                </a>
                <span class="home-paper-meta">
                  {(paper.venue || paper.year) && (
                    <span class="home-paper-venue">
                      {[paper.venue, paper.year].filter(Boolean).join(" · ")}
                    </span>
                  )}
                  <span class="home-paper-tag">{paper.category}</span>
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section class="home-section">
        <h2 class="home-section-title">概念库</h2>
        <p class="home-concepts">
          {conceptMocSlug ? (
            <a href={resolveRelative(currentSlug, conceptMocSlug)}>浏览概念目录 →</a>
          ) : null}{" "}
          共 {conceptCount} 篇概念笔记，按主题分类整理。
        </p>
      </section>
    </div>
  )
}

export default (() => Home) satisfies QuartzComponentConstructor
