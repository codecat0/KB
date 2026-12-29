import { PageLayout, SharedLayout } from "./quartz/cfg"
import type { FileTrieNode } from "./quartz/util/fileTrie"
import * as Component from "./quartz/components"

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

// components shared across all pages
export const sharedPageComponents: SharedLayout = {
  head: Component.Head(),
  header: [],
  afterBody: [],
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
