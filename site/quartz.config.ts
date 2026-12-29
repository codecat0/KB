import { QuartzConfig } from "./quartz/cfg"
import * as Plugin from "./quartz/plugins"

const config: QuartzConfig = {
  configuration: {
    pageTitle: "CodeCat's 科研笔记",
    pageTitleSuffix: "",
    enableSPA: true,
    enablePopovers: true,
    analytics: null,
    locale: "zh-CN",
    baseUrl: "codecat0.github.io/KB",
    ignorePatterns: ["private", "templates", ".obsidian"],
    defaultDateType: "created",
    theme: {
      fontOrigin: "googleFonts",
      cdnCaching: true,
      typography: {
        title: { name: "Noto Serif SC", weights: [600, 700] },
        header: { name: "Noto Serif SC", weights: [600, 700] },
        body: { name: "Source Serif 4", weights: [400, 600], includeItalic: true },
        code: { name: "IBM Plex Mono", weights: [400, 500] },
      },
      colors: {
        lightMode: {
          light: "#f6f1e7",
          lightgray: "#e2d9c6",
          gray: "#a69b87",
          darkgray: "#3c352b",
          dark: "#241f18",
          secondary: "#7f2b2b",
          tertiary: "#9a7b4f",
          highlight: "rgba(154, 123, 79, 0.14)",
          textHighlight: "#f2e2a680",
        },
        darkMode: {
          light: "#f6f1e7",
          lightgray: "#e2d9c6",
          gray: "#a69b87",
          darkgray: "#3c352b",
          dark: "#241f18",
          secondary: "#7f2b2b",
          tertiary: "#9a7b4f",
          highlight: "rgba(154, 123, 79, 0.14)",
          textHighlight: "#f2e2a680",
        },
      },
    },
  },
  plugins: {
    transformers: [
      Plugin.FrontMatter(),
      Plugin.CreatedModifiedDate({
        priority: ["frontmatter", "filesystem"],
      }),
      Plugin.SyntaxHighlighting({
        theme: {
          light: "github-light",
          dark: "github-light",
        },
        keepBackground: false,
      }),
      Plugin.ObsidianFlavoredMarkdown({ enableInHtmlEmbed: false }),
      Plugin.GitHubFlavoredMarkdown(),
      Plugin.TableOfContents(),
      Plugin.CrawlLinks({ markdownLinkResolution: "shortest", lazyLoad: true }),
      Plugin.Description(),
      Plugin.Latex({ renderEngine: "katex" }),
    ],
    filters: [Plugin.RemoveDrafts()],
    emitters: [
      Plugin.AliasRedirects(),
      Plugin.ComponentResources(),
      Plugin.ContentPage(),
      Plugin.FolderPage(),
      Plugin.TagPage(),
      Plugin.ContentIndex({
        enableSiteMap: true,
        enableRSS: false,
      }),
      Plugin.Assets(),
      Plugin.Static(),
      Plugin.Favicon(),
      Plugin.NotFoundPage(),
    ],
  },
}

export default config
