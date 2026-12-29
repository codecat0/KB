import { FullSlug, resolveRelative } from "../util/path"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"

const AboutLink: QuartzComponent = ({ fileData }: QuartzComponentProps) => {
  const slug = fileData.slug
  if (!slug) return null

  return (
    <a
      class={`about-link${slug === "about" ? " active" : ""}`}
      href={resolveRelative(slug, "about" as FullSlug)}
    >
      关于作者 →
    </a>
  )
}

export default (() => AboutLink) satisfies QuartzComponentConstructor
