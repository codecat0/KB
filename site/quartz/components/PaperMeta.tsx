import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"

type PaperFrontmatter = {
  authors?: unknown
  venue?: unknown
  year?: unknown
  method_name?: unknown
  来源?: unknown
  年份?: unknown
  机构?: unknown
  论文链接?: unknown
  Code?: unknown
  url?: unknown
  code?: unknown
}

function toText(value: unknown): string {
  if (typeof value === "string" || typeof value === "number") return String(value).trim()
  return ""
}

const PaperMeta: QuartzComponent = ({ fileData, displayClass }: QuartzComponentProps) => {
  const fm = (fileData.frontmatter ?? {}) as PaperFrontmatter
  const rawAuthors = Array.isArray(fm.authors) ? fm.authors : [fm.authors]
  const authors = rawAuthors.map(toText).filter((a) => a.length > 0)
  const venue = toText(fm.venue) || toText(fm.来源)
  const year = toText(fm.year) || toText(fm.年份)
  const method = toText(fm.method_name)
  const affiliation = toText(fm.机构)
  const paperUrl = toText(fm.论文链接) || toText(fm.url)
  const codeUrl = toText(fm.Code) || toText(fm.code)
  const slug = fileData.slug ?? ""
  const slugParts = slug.split("/")
  const category =
    slug.startsWith("Papers/") &&
    slugParts.length >= 3 &&
    slugParts[1] !== "_概念" &&
    slugParts[1] !== "assets"
      ? slugParts[1]
      : ""

  if (
    authors.length === 0 &&
    !venue &&
    !year &&
    !method &&
    !affiliation &&
    !paperUrl &&
    !codeUrl
  ) {
    return null
  }

  const hasLinks = Boolean(paperUrl || codeUrl)
  const hasFields = Boolean(venue || year || hasLinks)

  return (
    <section class={classNames(displayClass, "paper-meta")}>
      <div class={`paper-meta-grid${hasFields ? "" : " single"}`}>
        <div class="paper-meta-main">
          {(method || category) && (
            <div class="paper-meta-head">
              {method && <span class="paper-method">{method}</span>}
              {category && <span class="paper-task">{category}</span>}
            </div>
          )}
          {authors.length > 0 && <p class="paper-authors">{authors.join(" · ")}</p>}
          {affiliation && <p class="paper-affiliation">{affiliation}</p>}
        </div>
        {hasFields && (
          <dl class="paper-meta-fields">
            {(venue || year) && (
              <div class="paper-meta-field">
                <dt>发表</dt>
                <dd>{[venue, year].filter(Boolean).join(" · ")}</dd>
              </div>
            )}
            {hasLinks && (
              <div class="paper-meta-field">
                <dt>链接</dt>
                <dd>
                  {paperUrl && (
                    <a href={paperUrl} target="_blank" rel="noopener noreferrer">
                      原文 ↗
                    </a>
                  )}
                  {paperUrl && codeUrl && "　"}
                  {codeUrl && (
                    <a href={codeUrl} target="_blank" rel="noopener noreferrer">
                      代码 ↗
                    </a>
                  )}
                </dd>
              </div>
            )}
          </dl>
        )}
      </div>
    </section>
  )
}

export default (() => PaperMeta) satisfies QuartzComponentConstructor
