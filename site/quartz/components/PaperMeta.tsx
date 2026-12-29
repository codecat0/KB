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

  if (authors.length === 0 && !venue && !year && !method && !affiliation) {
    return null
  }

  return (
    <section class={classNames(displayClass, "paper-meta")}>
      {method && <span class="paper-method">{method}</span>}
      {authors.length > 0 && <p class="paper-authors">{authors.join(" · ")}</p>}
      {(venue || year) && <p class="paper-venue">{[venue, year].filter(Boolean).join(" · ")}</p>}
      {affiliation && <p class="paper-affiliation">{affiliation}</p>}
    </section>
  )
}

export default (() => PaperMeta) satisfies QuartzComponentConstructor
