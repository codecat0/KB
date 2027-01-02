import { PageLayout, SharedLayout } from "./quartz/cfg"
import type { QuartzComponentProps } from "./quartz/components/types"
import type { FileTrieNode } from "./quartz/util/fileTrie"
import * as Component from "./quartz/components"
import { interactionConfig } from "./interaction.config"

const explorerOptions = {
  folderDefaultState: "open" as const,
  filterFn: (node: FileTrieNode) => {
    if (node.slugSegment === "tags" || node.slugSegment === "assets" || node.slugSegment === "about") {
      return false
    }
    const tags = node.data?.tags
    return !(Array.isArray(tags) && tags.includes("MOC"))
  },
  mapFn: (node: FileTrieNode) => {
    if (node.slugSegment === "_概念") node.displayName = "概念"
  },
}

const isPaperArticle = (page: QuartzComponentProps) => {
  const slug = page.fileData.slug ?? ""
  if (!slug.startsWith("Papers/")) return false
  if (slug.endsWith("/index")) return false
  if (slug.split("/")[1] === "assets") return false
  return true
}

// components shared across all pages
export const sharedPageComponents: SharedLayout = {
  head: Component.Head(),
  header: [],
  afterBody: [
    Component.Sakura(),
    Component.ConditionalRender({
      component: Component.Engagement({
        supabaseUrl: interactionConfig.supabase.url,
        supabaseAnonKey: interactionConfig.supabase.anonKey,
      }),
      condition: isPaperArticle,
    }),
    Component.ConditionalRender({
      component: Component.Comments({
        provider: "giscus",
        options: {
          repo: interactionConfig.giscus.repo,
          repoId: interactionConfig.giscus.repoId,
          category: interactionConfig.giscus.category,
          categoryId: interactionConfig.giscus.categoryId,
          mapping: "pathname",
          strict: false,
          reactionsEnabled: true,
          inputPosition: "top",
          lang: "zh-CN",
        },
      }),
      condition: isPaperArticle,
    }),
  ],
  footer: Component.Footer({
    links: {
      GitHub: "https://github.com/codecat0/KB",
    },
  }),
}

// components for pages that display a single page (e.g. a single note)
export const defaultContentPageLayout: PageLayout = {
  beforeBody: [
    Component.ConditionalRender({
      component: Component.Home(),
      condition: (page) => page.fileData.slug === "index",
    }),
    Component.ConditionalRender({
      component: Component.Breadcrumbs(),
      condition: (page) => page.fileData.slug !== "index" && page.fileData.slug !== "about",
    }),
    Component.ConditionalRender({
      component: Component.ArticleTitle(),
      condition: (page) => page.fileData.slug !== "index",
    }),
    Component.ConditionalRender({
      component: Component.PaperMeta(),
      condition: (page) => page.fileData.slug !== "index" && page.fileData.slug !== "about",
    }),
    Component.ConditionalRender({
      component: Component.TagList(),
      condition: (page) => page.fileData.slug !== "index" && page.fileData.slug !== "about",
    }),
  ],
  left: [
    Component.PageTitle(),
    Component.AboutLink(),
    Component.MobileOnly(Component.Spacer()),
    Component.Flex({
      components: [
        {
          Component: Component.Search(),
          grow: true,
        },
      ],
    }),
    Component.Explorer(explorerOptions),
  ],
  right: [Component.DesktopOnly(Component.TableOfContents()), Component.Backlinks()],
}

// components for pages that display lists of pages  (e.g. tags or folders)
export const defaultListPageLayout: PageLayout = {
  beforeBody: [Component.Breadcrumbs(), Component.ArticleTitle(), Component.ContentMeta()],
  left: [
    Component.PageTitle(),
    Component.AboutLink(),
    Component.MobileOnly(Component.Spacer()),
    Component.Flex({
      components: [
        {
          Component: Component.Search(),
          grow: true,
        },
      ],
    }),
    Component.Explorer(explorerOptions),
  ],
  right: [],
}
