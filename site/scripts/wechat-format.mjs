import crypto from "node:crypto"
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import matter from "gray-matter"
import sharp from "sharp"
import { unified } from "unified"
import remarkParse from "remark-parse"
import remarkGfm from "remark-gfm"
import remarkMath from "remark-math"
import { toString as mdastToString } from "mdast-util-to-string"
import { mathjax } from "mathjax-full/js/mathjax.js"
import { TeX } from "mathjax-full/js/input/tex.js"
import { SVG } from "mathjax-full/js/output/svg.js"
import { liteAdaptor } from "mathjax-full/js/adaptors/liteAdaptor.js"
import { RegisterHTMLHandler } from "mathjax-full/js/handlers/html.js"
import { AllPackages } from "mathjax-full/js/input/tex/AllPackages.js"

const IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"])
const SKIP_DIRS = new Set([".obsidian", ".git", "node_modules"])
const CACHE_VERSION = "v3"
const REMOTE_CACHE_VERSION = "v1"
const TITLE_MAX = 32
const DIGEST_MAX = 120
const MAX_IMAGE_WIDTH = 1200
const MAX_IMAGE_BYTES = 950 * 1024
const MATH_DENSITY = 288
const MATH_CSS_SCALE = 4
const PLACEHOLDER_URL_LENGTH = 180
const TITLES_FILE = path.join(path.dirname(fileURLToPath(import.meta.url)), "wechat-titles.json")

export const DEFAULT_SITE_BASE = "https://codecat0.github.io/KB"
let titleOverrides = null

function getTitleOverride(basename) {
  if (!titleOverrides) {
    try {
      titleOverrides = JSON.parse(fs.readFileSync(TITLES_FILE, "utf8"))
    } catch {
      titleOverrides = {}
    }
  }
  return titleOverrides[basename] || null
}

function resolveWechatTitle(note) {
  const fm = note.frontmatter || {}
  const override = getTitleOverride(note.basename)
  const zhTitle = textField(fm.title_zh) || textField(fm.中文标题) || textField(override?.title)
  const venue = textField(override?.venue) || textField(fm.venue) || textField(fm.来源)
  if (zhTitle) return venue ? `【${venue}】${zhTitle}` : zhTitle
  return note.title
}
const TOKEN_RE = /wxmedia:\/\/[a-f0-9]{16,64}/g

const COLORS = {
  paper: "#f5f5f5",
  card: "#f7f7f7",
  lightgray: "#e5e5e5",
  gray: "#8c8c8c",
  darkgray: "#3f3f3f",
  dark: "#3f3f3f",
  secondary: "#576B95",
  tertiary: "#07C160",
  codeBg: "#f7f7f7",
}

const BODY_FONT =
  "-apple-system,BlinkMacSystemFont,'Helvetica Neue','PingFang SC','Hiragino Sans GB','Microsoft YaHei UI','Microsoft YaHei',Arial,sans-serif"
const CODE_FONT = "Menlo,Consolas,'Courier New',monospace"
const ACCENT = "#07C160"
const LINK_COLOR = "#576B95"
const CALLOUT_TITLE_COLOR = "#00bfff"

let mathDocument = null

function getMathDocument() {
  if (!mathDocument) {
    const adaptor = liteAdaptor()
    RegisterHTMLHandler(adaptor)
    const tex = new TeX({ packages: AllPackages })
    const svg = new SVG({ fontCache: "none" })
    mathDocument = {
      adaptor,
      doc: mathjax.document("", { InputJax: tex, OutputJax: svg }),
    }
  }
  return mathDocument
}

function sha256(data) {
  return crypto.createHash("sha256").update(data).digest("hex")
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
}

function escapeXml(value) {
  return escapeHtml(value).replace(/'/g, "&apos;")
}

function toPosix(value) {
  return value.split(path.sep).join("/")
}

function walk(dir, out = []) {
  if (!fs.existsSync(dir)) return out
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".") || SKIP_DIRS.has(entry.name)) continue
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) walk(full, out)
    else if (entry.isFile()) out.push(full)
  }
  return out
}

function slugifySegment(segment) {
  return segment
    .replace(/\s/g, "-")
    .replace(/&/g, "-and-")
    .replace(/%/g, "-percent")
    .replace(/\?/g, "")
    .replace(/#/g, "")
}

export function slugifyNotePath(relPath) {
  const withoutExt = relPath.replace(/\.md$/i, "")
  const slug = withoutExt.split("/").map(slugifySegment).join("/")
  return slug.replace(/_index$/, "index")
}

export function siteUrlForNote(note, siteBase = DEFAULT_SITE_BASE) {
  const base = String(siteBase || DEFAULT_SITE_BASE).replace(/\/+$/, "")
  return encodeURI(`${base}/${slugifyNotePath(note.relPath)}`)
}

function estimateLength(html) {
  return html.replace(TOKEN_RE, "x".repeat(PLACEHOLDER_URL_LENGTH)).length
}

function imageCaption(alt) {
  const text = String(alt || "").trim()
  if (!text) return ""
  if (/^\d+(?:x\d+)?$/i.test(text)) return ""
  if (/\.(?:png|jpe?g|gif|webp|svg|bmp)$/i.test(text)) return ""
  if (/^image[\s_-]*\d/i.test(text)) return ""
  return text
}

function normalizeTagList(raw) {
  if (!raw) return []
  const list = Array.isArray(raw) ? raw : String(raw).split(/[,，]/)
  return list.map((item) => String(item).trim()).filter(Boolean)
}

function formatVenueYear(venue, year) {
  if (venue && year && venue.includes(year)) return venue
  return [venue, year].filter(Boolean).join(" · ")
}

function textField(value) {
  if (typeof value === "string" || typeof value === "number") return String(value).trim()
  return ""
}

function makeArticleTitle(baseTitle, index, total) {
  const clean = baseTitle.replace(/\s+/g, " ").trim()
  if (total <= 1) {
    return clean.length <= TITLE_MAX ? clean : `${clean.slice(0, TITLE_MAX - 1)}…`
  }
  const suffix = `（${index + 1}/${total}）`
  const room = Math.max(1, TITLE_MAX - suffix.length)
  const trimmed = clean.length <= room ? clean : `${clean.slice(0, Math.max(1, room - 1))}…`
  return `${trimmed}${suffix}`
}

function makeDigest(text) {
  const clean = String(text).replace(/\s+/g, " ").trim()
  if (!clean) return ""
  return clean.length <= DIGEST_MAX ? clean : `${clean.slice(0, DIGEST_MAX - 1)}…`
}

const COVER_STRONG_RE =
  /(架构图|架构|框架图|框架|总体结构|总体流程|整体结构|整体流程|网络结构|模型结构|模块结构|结构图|方法概览|方法框架|方法总体|方法结构|系统结构|系统框架|训练流程|推理流程|architecture|architectural|framework|overview|model structure|proposed method|proposed framework)/i
const COVER_FLOW_RE = /(pipeline|workflow|流程|schematic|diagram|示意图)/i
const COVER_MEDIUM_RE =
  /(模型|网络|方法|模块|编码器|解码器|结构|原理|encoder|decoder|backbone|network|model|method|module|structure|illustration)/i
const COVER_NEGATIVE_RE =
  /(结果|对比|可视化|定性|定量|消融|曲线|热力图|混淆矩阵|失败|成功案例|示例|分布|指标|性能|表格|预测|召回|精确率|分数|metric|result|comparison|visualization|ablation|curve|heatmap|confusion|case study|example|distribution|performance|table|ground truth|prediction)/gi
const COVER_NEGATIVE_FILE_RE =
  /(result|case|ablation|curve|vis|example|compare|comparison|table|heatmap|dist|metric)/i
const COVER_ARCH_FILE_RE =
  /(?:^|[_\-. ])(arc|arch|architecture|framework|overview|structure|fig1|figure1|fig_1)(?:[_\-.]|$)/i
const COVER_FLOW_FILE_RE = /(pipeline|workflow|method|model|main|scheme|diagram)/i
const COVER_POSITIVE_HEADING_RE = /(方法|模型|网络|架构|框架|概述|原理|流程|设计)/i
const COVER_NEGATIVE_HEADING_RE = /(实验|结果|消融|讨论|评估|对比|可视化)/i

function stripMarkdownForContext(line) {
  return String(line)
    .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/[`*_>#-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 220)
}

function imageContextsFromMarkdown(markdown) {
  const contexts = new Map()
  const lines = String(markdown).split(/\r?\n/)
  let heading = ""
  const imageRe = /!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]
    const headingMatch = line.match(/^\s{0,3}(#{1,6})\s+(.+)$/)
    if (headingMatch) {
      heading = stripMarkdownForContext(headingMatch[2])
      continue
    }
    imageRe.lastIndex = 0
    let match
    while ((match = imageRe.exec(line))) {
      const url = match[2].trim().replace(/^<|>$/g, "")
      const before = []
      for (let j = i - 1; j >= 0 && before.length < 2 && i - j <= 4; j -= 1) {
        const text = stripMarkdownForContext(lines[j])
        if (text) before.unshift(text)
      }
      const after = []
      for (let j = i + 1; j < lines.length && after.length < 2 && j - i <= 4; j += 1) {
        const text = stripMarkdownForContext(lines[j])
        if (text) after.push(text)
      }
      const entry = {
        alt: match[1] || "",
        heading,
        before: before.join(" "),
        after: after.join(" "),
        line: stripMarkdownForContext(line),
      }
      const list = contexts.get(url) || []
      list.push(entry)
      contexts.set(url, list)
    }
  }
  return contexts
}

function scoreCoverCandidate(candidate) {
  const alt = candidate.alt || ""
  const source = candidate.source || ""
  let basename = source
  try {
    const parsed = new URL(source)
    basename = path.posix.basename(parsed.pathname)
  } catch {
    basename = path.posix.basename(source.split("?")[0])
  }
  const heading = candidate.context?.heading || ""
  const near = `${candidate.context?.before || ""} ${candidate.context?.after || ""}`
  const label = `${alt} ${basename} ${heading}`
  const all = `${label} ${near}`
  const reasons = []
  let score = 0

  if (COVER_STRONG_RE.test(all)) {
    score += COVER_STRONG_RE.test(label) ? 22 : 18
    reasons.push("架构/框架/总览")
  }
  if (COVER_FLOW_RE.test(all)) {
    score += COVER_FLOW_RE.test(label) ? 8 : 4
    if (!COVER_STRONG_RE.test(all)) reasons.push("流程/示意图")
  }
  if (COVER_MEDIUM_RE.test(all)) {
    score += COVER_MEDIUM_RE.test(label) ? 5 : 2
  }
  const negatives = new Set((all.match(COVER_NEGATIVE_RE) || []).map((word) => word.toLowerCase()))
  if (negatives.size > 0) {
    score -= Math.min(negatives.size, 4) * 4
    reasons.push("含结果/对比类词")
  }
  if (COVER_POSITIVE_HEADING_RE.test(heading)) score += 8
  if (COVER_NEGATIVE_HEADING_RE.test(heading)) score -= 8
  if (COVER_ARCH_FILE_RE.test(basename)) score += 10
  if (COVER_FLOW_FILE_RE.test(basename)) score += 4
  if (COVER_NEGATIVE_FILE_RE.test(basename)) score -= 8

  const width = Number(candidate.item.width || 0)
  const height = Number(candidate.item.height || 0)
  if (width && height) {
    if (width < 180 || height < 100) score -= 12
    else if (width >= 500 && height >= 260) score += 3
    const ratio = width / height
    if (ratio >= 1.15 && ratio <= 3.2) score += 2
    else if (ratio < 0.7) score -= 2
  }
  if (candidate.inline && !(candidate.widthHint && candidate.widthHint >= 300)) score -= 4
  if (candidate.order === 0) score += 1.5
  else score -= Math.min(2, candidate.order * 0.12)

  return { score, reason: reasons.join("、") || "正文图片" }
}

export function collectionMetaForRelPath(relPath) {
  const rel = String(relPath).replace(/^Papers\//, "")
  const parts = rel.split("/")
  const dirs = parts.slice(0, -1)
  if (dirs.length === 0) return { path: "科研笔记", name: "科研笔记" }
  if (dirs[0] === "_概念") {
    const sub = dirs.slice(1).join(" / ")
    return { path: dirs.join("/"), name: sub ? `概念笔记 · ${sub}` : "概念笔记" }
  }
  return { path: dirs.join("/"), name: dirs.join(" / ") }
}

const COLLECTION_ORDER = [
  "图像分割",
  "多模态",
  "目标检测",
  "即插即用模块",
  "无监督",
  "生存预测",
  "_概念/10-数据集",
  "_概念/11-深度学习基础",
]

function collectionSortKey(pathValue) {
  const index = COLLECTION_ORDER.indexOf(pathValue)
  return `${index >= 0 ? String(index).padStart(3, "0") : "999"}|${pathValue}`
}

export function buildCollections(articles) {
  const map = new Map()
  for (const article of articles) {
    const meta = collectionMetaForRelPath(article.relPath)
    let entry = map.get(meta.path)
    if (!entry) {
      entry = { path: meta.path, name: meta.name, articles: [] }
      map.set(meta.path, entry)
    }
    entry.articles.push(article)
  }
  return [...map.values()]
    .sort((a, b) => collectionSortKey(a.path).localeCompare(collectionSortKey(b.path), "zh-CN"))
    .map((collection) => ({
      path: collection.path,
      name: collection.name,
      count: collection.articles.length,
      articles: collection.articles.slice().sort((a, b) => a.relPath.localeCompare(b.relPath, "zh-CN")),
    }))
}

function detectImageExt(buffer) {
  if (buffer.length >= 8 && buffer[0] === 0x89 && buffer[1] === 0x50 && buffer[2] === 0x4e && buffer[3] === 0x47) return ".png"
  if (buffer.length >= 3 && buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) return ".jpg"
  if (buffer.length >= 12 && buffer.toString("ascii", 0, 4) === "RIFF" && buffer.toString("ascii", 8, 12) === "WEBP") return ".webp"
  if (buffer.length >= 6 && (buffer.toString("ascii", 0, 6) === "GIF87a" || buffer.toString("ascii", 0, 6) === "GIF89a")) return ".gif"
  if (buffer.length >= 2 && buffer[0] === 0x42 && buffer[1] === 0x4d) return ".bmp"
  const head = buffer.slice(0, 1024).toString("utf8").trimStart().toLowerCase()
  if (head.startsWith("<svg") || (head.startsWith("<?xml") && head.includes("<svg"))) return ".svg"
  return ""
}

function extFromContentType(contentType) {
  const map = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/svg+xml": ".svg",
  }
  return map[contentType] || ""
}

function extFromUrl(url) {
  try {
    const ext = path.posix.extname(new URL(url).pathname).toLowerCase()
    return IMAGE_EXTS.has(ext) ? ext : ""
  } catch {
    return ""
  }
}

class MediaStore {
  constructor(cacheDir) {
    this.cacheDir = cacheDir
    this.mediaDir = path.join(cacheDir, "media")
    this.remoteDir = path.join(cacheDir, "remote")
    fs.mkdirSync(this.mediaDir, { recursive: true })
    this.items = new Map()
    this.pending = new Map()
  }

  sidecarPath(key) {
    return path.join(this.mediaDir, `${key}.json`)
  }

  filePath(key, ext) {
    return path.join(this.mediaDir, `${key}.${ext}`)
  }

  loadCached(key) {
    const sidecar = this.sidecarPath(key)
    if (!fs.existsSync(sidecar)) return null
    try {
      const meta = JSON.parse(fs.readFileSync(sidecar, "utf8"))
      const file = this.filePath(key, meta.ext)
      if (!fs.existsSync(file)) return null
      return { ...meta, key, filePath: file }
    } catch {
      return null
    }
  }

  saveItem(key, buffer, meta) {
    const file = this.filePath(key, meta.ext)
    fs.writeFileSync(file, buffer)
    fs.writeFileSync(
      this.sidecarPath(key),
      JSON.stringify({ ...meta, size: buffer.length }, null, 2),
    )
    const item = { ...meta, key, filePath: file, size: buffer.length }
    this.items.set(key, item)
    return item
  }

  remember(item) {
    if (item) this.items.set(item.key, item)
    return item
  }

  async addImage(absPath) {
    if (!fs.existsSync(absPath)) throw new Error(`Image not found: ${absPath}`)
    const bytes = fs.readFileSync(absPath)
    const ext = path.extname(absPath).toLowerCase()
    return this.addImageBuffer(bytes, ext, toPosix(absPath))
  }

  async addImageBuffer(bytes, rawExt, sourceLabel) {
    const ext = rawExt === ".jpeg" ? ".jpg" : rawExt || ".png"
    const key = sha256(Buffer.concat([Buffer.from(`image|${CACHE_VERSION}|`), bytes]))
    if (this.items.has(key)) return this.items.get(key)
    if (this.pending.has(key)) return this.pending.get(key)

    const cached = this.loadCached(key)
    if (cached) return this.remember(cached)

    const promise = (async () => {
      const srcOptions = {}
      if (ext === ".svg") srcOptions.density = 144
      const base = sharp(bytes, srcOptions).rotate()
      const originalMeta = await sharp(bytes, srcOptions).metadata()
      const resized = originalMeta.width && originalMeta.width > MAX_IMAGE_WIDTH
        ? base.resize({ width: MAX_IMAGE_WIDTH, withoutEnlargement: true })
        : base

      const tryJpeg = async (widthLimit) => {
        const input = widthLimit
          ? sharp(bytes, srcOptions).rotate().resize({ width: widthLimit, withoutEnlargement: true })
          : sharp(bytes, srcOptions).rotate()
        for (const quality of [88, 82, 76, 70]) {
          const out = await input
            .clone()
            .flatten({ background: "#ffffff" })
            .jpeg({ quality, mozjpeg: true })
            .toBuffer()
          if (out.length <= MAX_IMAGE_BYTES) return out
        }
        return null
      }

      let output
      let outputExt
      let mime

      if (ext === ".png" || ext === ".svg") {
        const png = await resized.clone().flatten({ background: "#ffffff" }).png({ compressionLevel: 9 }).toBuffer()
        if (png.length <= MAX_IMAGE_BYTES) {
          output = png
          outputExt = "png"
          mime = "image/png"
        } else {
          output = await tryJpeg(MAX_IMAGE_WIDTH)
          if (!output) output = await tryJpeg(900)
          outputExt = "jpg"
          mime = "image/jpeg"
        }
      } else {
        output = await tryJpeg(MAX_IMAGE_WIDTH)
        if (!output) output = await tryJpeg(900)
        outputExt = "jpg"
        mime = "image/jpeg"
      }

      if (!output) throw new Error(`Unable to compress image below 1MB: ${sourceLabel}`)
      const outMeta = await sharp(output).metadata()
      return this.saveItem(key, output, {
        kind: "image",
        ext: outputExt,
        mime,
        width: outMeta.width,
        height: outMeta.height,
        cssWidth: null,
        source: sourceLabel,
      })
    })()

    this.pending.set(key, promise)
    try {
      return await promise
    } finally {
      this.pending.delete(key)
    }
  }

  async addRemoteImage(url) {
    const rawKey = sha256(`remote|${REMOTE_CACHE_VERSION}|${url}`)
    const sidecarPath = path.join(this.remoteDir, `${rawKey}.json`)
    if (fs.existsSync(sidecarPath)) {
      try {
        const meta = JSON.parse(fs.readFileSync(sidecarPath, "utf8"))
        const filePath = path.join(this.remoteDir, meta.file)
        if (fs.existsSync(filePath)) {
          return await this.addImageBuffer(fs.readFileSync(filePath), meta.ext || path.extname(meta.file), url)
        }
      } catch {
        // 缓存损坏时重新下载
      }
    }

    const res = await fetch(url, {
      redirect: "follow",
      signal: AbortSignal.timeout(30000),
      headers: {
        "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
        accept: "image/avif,image/webp,image/png,image/jpeg,image/svg+xml,image/*,*/*;q=0.8",
      },
    })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const buffer = Buffer.from(await res.arrayBuffer())
    if (buffer.length === 0) throw new Error("响应内容为空")
    if (buffer.length > 30 * 1024 * 1024) throw new Error("图片文件超过 30MB")

    const contentType = (res.headers.get("content-type") || "").split(";")[0].trim().toLowerCase()
    const ext = detectImageExt(buffer) || extFromContentType(contentType) || extFromUrl(url)
    if (!ext) {
      throw new Error(`无法识别的图片格式${contentType ? `（${contentType}）` : ""}`)
    }
    fs.mkdirSync(this.remoteDir, { recursive: true })
    const fileName = `${rawKey}${ext}`
    fs.writeFileSync(path.join(this.remoteDir, fileName), buffer)
    fs.writeFileSync(
      sidecarPath,
      JSON.stringify(
        {
          url,
          finalUrl: res.url || url,
          file: fileName,
          ext,
          contentType,
          size: buffer.length,
          fetchedAt: new Date().toISOString(),
        },
        null,
        2,
      ),
    )
    return this.addImageBuffer(buffer, ext, url)
  }

  async addMath(tex, display) {
    const clean = String(tex).trim()
    const key = sha256(`math|${CACHE_VERSION}|${display ? "D" : "I"}|${clean}`)
    if (this.items.has(key)) return this.items.get(key)
    if (this.pending.has(key)) return this.pending.get(key)
    const cached = this.loadCached(key)
    if (cached) return this.remember(cached)

    const promise = (async () => {
      const { adaptor, doc } = getMathDocument()
      const node = doc.convert(clean, { display })
      const svg = adaptor.innerHTML(node)
      if (!svg || /<merror/i.test(svg)) throw new Error("MathJax could not parse formula")
      const output = await sharp(Buffer.from(svg), { density: MATH_DENSITY })
        .png({ compressionLevel: 9 })
        .toBuffer()
      const outMeta = await sharp(output).metadata()
      const cssWidth = Math.round((outMeta.width / MATH_CSS_SCALE) * 100) / 100
      return this.saveItem(key, output, {
        kind: "math",
        ext: "png",
        mime: "image/png",
        width: outMeta.width,
        height: outMeta.height,
        cssWidth,
        display,
      })
    })()

    this.pending.set(key, promise)
    try {
      return await promise
    } finally {
      this.pending.delete(key)
    }
  }

  async addCover({ title, category, subtitle }) {
    const key = sha256(`cover|wrap2|${title}|${category}|${subtitle}`)
    if (this.items.has(key)) return this.items.get(key)
    if (this.pending.has(key)) return this.pending.get(key)
    const cached = this.loadCached(key)
    if (cached) return this.remember(cached)

    const promise = (async () => {
      const svg = buildCoverSvg({ title, category, subtitle })
      const output = await sharp(Buffer.from(svg)).png({ compressionLevel: 9 }).toBuffer()
      const outMeta = await sharp(output).metadata()
      return this.saveItem(key, output, {
        kind: "cover",
        ext: "png",
        mime: "image/png",
        width: outMeta.width,
        height: outMeta.height,
        cssWidth: null,
      })
    })()

    this.pending.set(key, promise)
    try {
      return await promise
    } finally {
      this.pending.delete(key)
    }
  }

  async addCoverFromImage(imageItem) {
    const key = sha256(`cover-image|wrap1|${imageItem.key}`)
    if (this.items.has(key)) return this.items.get(key)
    if (this.pending.has(key)) return this.pending.get(key)
    const cached = this.loadCached(key)
    if (cached) return this.remember(cached)

    const promise = (async () => {
      const buffer = fs.readFileSync(imageItem.filePath)
      return this.saveItem(key, buffer, {
        kind: "cover",
        ext: imageItem.ext,
        mime: imageItem.mime,
        width: imageItem.width,
        height: imageItem.height,
        cssWidth: null,
        source: imageItem.source || "",
        derivedFrom: imageItem.key,
      })
    })()

    this.pending.set(key, promise)
    try {
      return await promise
    } finally {
      this.pending.delete(key)
    }
  }

  descriptors() {
    return [...this.items.values()]
  }
}

function wrapCoverTitle(title, maxUnits, maxLines) {
  const clean = String(title).replace(/\s+/g, " ").trim()
  if (!clean) return []
  const unit = (ch) => (/[\u2e80-\u9fff\uf900-\ufaff]/.test(ch) ? 1 : /[A-Z]/.test(ch) ? 0.62 : 0.55)
  const widthOf = (text) => [...text].reduce((sum, ch) => sum + unit(ch), 0)
  const lines = []
  let current = ""
  let used = 0
  const pushCurrent = () => {
    if (current.trim()) lines.push(current.trim())
    current = ""
    used = 0
  }
  const appendChars = (word) => {
    for (const ch of word) {
      const w = unit(ch)
      if (used + w > maxUnits && current.trim()) pushCurrent()
      current += ch
      used += w
    }
  }
  const words = clean.includes(" ") ? clean.split(" ") : [clean]
  for (const word of words) {
    if (!word) continue
    const wordWidth = widthOf(word)
    if (current && used + unit(" ") + wordWidth > maxUnits) pushCurrent()
    if (!current && wordWidth > maxUnits) {
      appendChars(word)
      continue
    }
    if (current) {
      current += ` ${word}`
      used += unit(" ") + wordWidth
    } else {
      current = word
      used = wordWidth
    }
  }
  pushCurrent()
  if (lines.length <= maxLines) return lines
  const kept = lines.slice(0, maxLines)
  let last = kept[maxLines - 1]
  while (last.length > 1 && widthOf(`${last}…`) > maxUnits) last = last.slice(0, -1)
  kept[maxLines - 1] = `${last.replace(/[，,。.；;\s]+$/, "")}…`
  return kept
}

function buildCoverSvg({ title, category, subtitle }) {
  const lines = wrapCoverTitle(title, 17.5, 3)
  const titleFont = lines.some((line) => line.length > 20) ? 36 : 40
  const lineHeight = titleFont * 1.28
  const startY = lines.length >= 3 ? 130 : lines.length === 2 ? 148 : 176
  const titleTspans = lines
    .map((line, index) => `<tspan x="60" dy="${index === 0 ? 0 : lineHeight}">${escapeXml(line)}</tspan>`)
    .join("")
  const subtitleText = String(subtitle || "").trim().slice(0, 48)
  const categoryText = String(category || "科研笔记").trim().slice(0, 12)

  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="383" viewBox="0 0 900 383">
  <rect width="900" height="383" fill="${COLORS.paper}"/>
  <rect x="22" y="22" width="856" height="339" fill="none" stroke="${COLORS.lightgray}" stroke-width="1.5"/>
  <rect x="22" y="22" width="6" height="339" fill="${COLORS.secondary}"/>
  <text x="60" y="72" font-family="Menlo,Consolas,monospace" font-size="15" letter-spacing="3" fill="${COLORS.secondary}">RESEARCH NOTES</text>
  <text x="840" y="72" text-anchor="end" font-family="Songti SC,Noto Serif SC,STSong,serif" font-size="16" fill="${COLORS.gray}">${escapeXml(categoryText)}</text>
  <line x1="60" y1="88" x2="840" y2="88" stroke="${COLORS.lightgray}" stroke-width="1"/>
  <text x="60" y="${startY}" font-family="Songti SC,Noto Serif SC,STSong,Georgia,serif" font-size="${titleFont}" font-weight="700" fill="${COLORS.dark}" letter-spacing="0.5">${titleTspans}</text>
  <text x="60" y="300" font-family="Songti SC,Noto Serif SC,STSong,Georgia,serif" font-size="16" fill="${COLORS.gray}">${escapeXml(subtitleText)}</text>
  <line x1="60" y1="322" x2="840" y2="322" stroke="${COLORS.lightgray}" stroke-width="1"/>
  <text x="60" y="347" font-family="Songti SC,Noto Serif SC,STSong,serif" font-size="13" fill="${COLORS.gray}">CodeCat's 科研笔记</text>
  <text x="840" y="347" text-anchor="end" font-family="Menlo,Consolas,monospace" font-size="11" fill="${COLORS.gray}">codecat0.github.io/KB</text>
</svg>`
}

function buildNoteIndex(markdownFiles, vaultDir) {
  const byPath = new Map()
  const byName = new Map()
  const byAlias = new Map()
  const all = []
  for (const absPath of markdownFiles) {
    const relPath = toPosix(path.relative(vaultDir, absPath))
    const relKey = relPath.replace(/\.md$/i, "")
    let data = {}
    try {
      data = matter(fs.readFileSync(absPath, "utf8")).data || {}
    } catch {
      data = {}
    }
    const basename = path.basename(relKey)
    const note = { absPath, relPath, relKey, basename, frontmatter: data }
    all.push(note)
    byPath.set(relKey, note)
    if (!byName.has(basename)) byName.set(basename, [])
    byName.get(basename).push(note)
    const aliases = normalizeTagList(data.aliases)
    for (const alias of aliases) {
      if (!byAlias.has(alias)) byAlias.set(alias, [])
      byAlias.get(alias).push(note)
    }
  }

  const pickBest = (list) => {
    if (!list || list.length === 0) return null
    return [...list].sort((a, b) => {
      const as = a.relPath.split("/").length
      const bs = b.relPath.split("/").length
      return as - bs || a.relPath.length - b.relPath.length || a.relPath.localeCompare(b.relPath)
    })[0]
  }

  return {
    all,
    byPath,
    resolve(target, currentNote) {
      let clean = String(target || "").trim().replace(/\\/g, "/")
      const hashIndex = clean.indexOf("#")
      if (hashIndex >= 0) clean = clean.slice(0, hashIndex)
      clean = clean.replace(/^\/+/, "").replace(/\.md$/i, "")
      if (!clean) return null

      const candidates = []
      if (clean.startsWith("Papers/")) candidates.push(clean)
      else candidates.push(`Papers/${clean}`)
      if (currentNote) {
        const rel = path.posix.normalize(path.posix.join(path.posix.dirname(currentNote.relPath), clean))
        candidates.push(rel.replace(/\.md$/i, ""))
      }
      for (const candidate of candidates) {
        const found = byPath.get(candidate)
        if (found) return found
      }
      const base = path.posix.basename(clean)
      return pickBest(byName.get(clean)) || pickBest(byName.get(base)) || pickBest(byAlias.get(clean)) || null
    },
  }
}

function resolveAssetPath(target, note, ctx) {
  const normalized = String(target || "").replace(/\\/g, "/").replace(/^\.\//, "").trim()
  if (!normalized) return null
  const candidates = []
  if (ctx.note) {
    candidates.push(path.resolve(ctx.vaultDir, path.dirname(note.relPath), normalized))
  }
  candidates.push(path.join(ctx.vaultDir, normalized))
  candidates.push(path.join(ctx.papersDir, normalized))
  if (/^pic\//i.test(normalized)) candidates.push(path.join(ctx.picDir, normalized.slice(4)))
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate
  }
  return ctx.imagesByBasename.get(path.basename(normalized)) || null
}

function protectFences(source) {
  const lines = source.split("\n")
  const fences = []
  const out = []
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]
    const match = line.match(/^[ \t]*(`{3,}|~{3,})/)
    if (match) {
      const marker = match[1]
      const ch = marker[0]
      const len = marker.length
      const closeRe = new RegExp(`^[ \\t]*${ch === "`" ? "`" : "~"}{${len},}\\s*$`)
      const block = [line]
      let j = i + 1
      while (j < lines.length) {
        block.push(lines[j])
        if (closeRe.test(lines[j])) break
        j += 1
      }
      fences.push(block.join("\n"))
      out.push(`\u0000WXFENCE${fences.length - 1}\u0000`)
      i = j
    } else {
      out.push(line)
    }
  }
  return { source: out.join("\n"), fences }
}

function rewriteWikiSyntax(content, note, ctx) {
  const { source, fences } = protectFences(content)
  const assets = new Map()
  const links = new Map()
  const missing = []

  const registerAsset = (absPath, alias) => {
    const id = String(assets.size)
    assets.set(id, { absPath, alt: alias || "" })
    return id
  }

  const registerLink = (target, label) => {
    const id = String(links.size)
    links.set(id, { target, label: label || "" })
    return id
  }

  const processSegment = (segment) => {
    let result = segment.replace(/!\[\[([^\]\n]+)\]\]/g, (whole, body) => {
      const pipe = body.indexOf("|")
      const target = (pipe >= 0 ? body.slice(0, pipe) : body).trim()
      const alias = pipe >= 0 ? body.slice(pipe + 1).trim() : ""
      const ext = path.extname(target).toLowerCase()
      if (!IMAGE_EXTS.has(ext)) {
        const id = registerLink(target, alias || path.posix.basename(target))
        return `[${(alias || path.posix.basename(target)).replace(/]/g, "\\]")}](wxlink://${id})`
      }
      const absPath = resolveAssetPath(target, note, ctx)
      if (!absPath) {
        missing.push(target)
        return `[图片缺失：${target}]`
      }
      const id = registerAsset(absPath, alias)
      const alt = alias.replace(/[\[\]\\\n]/g, " ").trim()
      return `![${alt}](wxasset://${id})`
    })

    result = result.replace(/\[\[([^\]\n]+)\]\]/g, (whole, body) => {
      const pipe = body.indexOf("|")
      const target = (pipe >= 0 ? body.slice(0, pipe) : body).trim()
      const rawLabel = pipe >= 0 ? body.slice(pipe + 1).trim() : ""
      if (!target) return whole
      const label = rawLabel || (target.includes("/") ? path.posix.basename(target) : target)
      const id = registerLink(target, label)
      return `[${label.replace(/]/g, "\\]")}](wxlink://${id})`
    })
    return result
  }

  const processed = source
    .split("\n")
    .map((line) => line.split(/(`+[^`\n]*`+)/g).map((part) => (part.startsWith("`") ? part : processSegment(part))).join(""))
    .join("\n")

  const restored = processed.replace(/\u0000WXFENCE(\d+)\u0000/g, (_, index) => fences[Number(index)] ?? "")
  return { markdown: restored, assets, links, missing }
}

function normalizeMultilineMath(source) {
  const { source: fenced, fences } = protectFences(source)
  const segments = fenced.split(/(`+[^`\n]*`+)/g)
  const normalized = segments
    .map((segment, index) =>
      index % 2 === 1
        ? segment
        : segment.replace(/\$\$([\s\S]*?)\$\$/g, (whole, inner) => {
            const collapsed = inner.replace(/[ \t]*\r?\n[ \t]*/g, " ").trim()
            if (!collapsed || collapsed === inner.trim()) return whole
            return `$$${collapsed}$$`
          }),
    )
    .join("")
  return normalized.replace(/\u0000WXFENCE(\d+)\u0000/g, (_, index) => fences[Number(index)] ?? "")
}

function getAlign(index, aligns) {
  const align = aligns?.[index]
  return align === "center" || align === "right" ? align : "left"
}

function analyzeCallout(blockquote) {
  const first = blockquote.children?.[0]
  if (!first || first.type !== "paragraph") return null
  const text = mdastToString(first).trim()
  const match = text.match(/^\[!([^\]\n]+)\][ \t]*([^\n]*)(?:\n([\s\S]*))?$/)
  if (!match) return null
  const rawType = match[1].trim()
  const lowerType = rawType.toLowerCase()
  const titleFromMarker = match[2].trim()
  const defaults = {
    note: "阅读说明",
    summary: "总结",
    "总结": "总结",
    tip: "提示",
    info: "说明",
    warning: "注意",
    danger: "注意",
  }
  const info = {
    type: lowerType,
    rawType,
    title: titleFromMarker || defaults[lowerType] || rawType || "提示",
  }
  const children = [...blockquote.children]
  const firstChildren = [...(first.children || [])]
  for (let index = 0; index < firstChildren.length; index += 1) {
    const child = firstChildren[index]
    if (child.type !== "text") continue
    const marker = child.value.match(/^\s*\[![^\]\n]+\][ \t]*[^\n]*(?:\n|$)/)
    if (!marker) continue
    const rest = child.value.slice(marker[0].length)
    if (rest.trim()) firstChildren[index] = { ...child, value: rest }
    else firstChildren.splice(index, 1)
    break
  }
  const hasContent = firstChildren.some((child) => !(child.type === "text" && !child.value.trim()))
  if (hasContent) children[0] = { ...first, children: firstChildren }
  else children.shift()
  return { info, children }
}

function calloutInfo(blockquote) {
  return analyzeCallout(blockquote)?.info || null
}

const GREEK_LETTERS = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε",
  zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
  lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ",
  tau: "τ", upsilon: "υ", phi: "φ", varphi: "φ", chi: "χ", psi: "ψ", omega: "ω",
  Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π", Sigma: "Σ",
  Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
}

const SCRIPT_LETTERS = {
  A: "𝒜", B: "ℬ", C: "𝒞", D: "𝒟", E: "ℰ", F: "ℱ", G: "𝒢", H: "ℋ", I: "ℐ",
  J: "𝒥", K: "𝒦", L: "ℒ", M: "ℳ", N: "𝒩", O: "𝒪", P: "𝒫", Q: "𝒬", R: "ℛ",
  S: "𝒮", T: "𝒯", U: "𝒰", V: "𝒱", W: "𝒲", X: "𝒳", Y: "𝒴", Z: "𝒵",
}

const BLACKBOARD_LETTERS = {
  C: "ℂ", H: "ℍ", N: "ℕ", P: "ℙ", Q: "ℚ", R: "ℝ", Z: "ℤ",
}

function simpleInlineMath(tex) {
  const clean = String(tex || "").trim()
  if (!clean || clean.length > 18) return null
  const plain = clean.match(/^[A-Za-z]$/)
  if (plain) return `<em>${escapeHtml(plain[0])}</em>`
  const shortWord = clean.match(/^[A-Za-z0-9]{1,3}$/)
  if (shortWord) return `<em>${escapeHtml(shortWord[0])}</em>`
  if (/^\d+(?:\.\d+)?$/.test(clean)) return escapeHtml(clean)
  const command = clean.match(/^\\([A-Za-z]+)$/)
  if (command && GREEK_LETTERS[command[1]]) return escapeHtml(GREEK_LETTERS[command[1]])
  const styled = clean.match(/^\\(mathcal|mathbb|mathbf|mathrm|text)\{([^{}]+)\}$/)
  if (styled) {
    const [, style, body] = styled
    if (/^[A-Za-z]$/.test(body)) {
      if (style === "mathcal") return SCRIPT_LETTERS[body] ? SCRIPT_LETTERS[body] : `<em>${escapeHtml(body)}</em>`
      if (style === "mathbb") return BLACKBOARD_LETTERS[body] ? BLACKBOARD_LETTERS[body] : escapeHtml(body)
      if (style === "mathbf") return `<strong>${escapeHtml(body)}</strong>`
      return escapeHtml(body)
    }
    if (/^[A-Za-z0-9]{1,4}$/.test(body)) {
      if (style === "mathbf") return `<strong>${escapeHtml(body)}</strong>`
      return escapeHtml(body)
    }
  }
  return null
}

class ArticleRenderer {
  constructor({ note, ctx, mediaStore }) {
    this.note = note
    this.ctx = ctx
    this.mediaStore = mediaStore
    this.warnings = []
    this.assetRefs = new Map()
    this.linkRefs = new Map()
    this.imageContexts = new Map()
    this.bodyImageCandidates = []
    this.bodyImageKeys = new Set()
    this.currentSiteUrl = siteUrlForNote(note, ctx.siteBase)
  }

  consumeImageContext(url) {
    const list = this.imageContexts.get(url)
    if (!list || list.length === 0) return null
    return list.shift()
  }

  recordBodyImage(item, { alt, inline, widthHint, url, context }) {
    if (!item || item.kind !== "image") return
    if (this.bodyImageKeys.has(item.key)) return
    this.bodyImageKeys.add(item.key)
    const source = item.source || url || ""
    const candidate = {
      item,
      alt: alt || "",
      inline: Boolean(inline),
      widthHint,
      source,
      context,
      order: this.bodyImageCandidates.length,
    }
    const scored = scoreCoverCandidate(candidate)
    candidate.score = scored.score
    candidate.reason = scored.reason
    this.bodyImageCandidates.push(candidate)
  }

  chooseCoverImage() {
    if (this.bodyImageCandidates.length === 0) return null
    return this.bodyImageCandidates.slice().sort((a, b) => b.score - a.score || a.order - b.order)[0]
  }

  warn(message) {
    if (!this.warnings.includes(message)) this.warnings.push(message)
  }

  renderImageHtml(item, alt, widthHint, inline) {
    this.ctx.usedMedia.add(item.key)
    const widthStyle = widthHint ? `width:${widthHint}px;` : ""
    const altAttr = escapeHtml(alt || "")
    if (inline) {
      return `<img src="wxmedia://${item.key}" alt="${altAttr}" style="display:inline-block;vertical-align:middle;max-width:100%;height:auto;${widthStyle}margin:0 1px;border-radius:4px;"/>`
    }
    const img = `<img src="wxmedia://${item.key}" alt="${altAttr}" style="display:block;max-width:100%;height:auto;${widthStyle}margin:0.1em auto 0.5em;border-radius:4px;"/>`
    const caption = imageCaption(alt)
    if (caption) {
      return `<figure style="margin:1.5em 8px;color:#3f3f3f;">${img}<figcaption style="text-align:center;color:rgba(63,63,63,0.5);font-size:0.8em;">${escapeHtml(caption)}</figcaption></figure>`
    }
    return `<section style="margin:1.5em 8px;text-align:center;">${img}</section>`
  }

  async imageBlock(absPath, alt, widthHint, coverMeta = {}) {
    let item
    try {
      item = await this.mediaStore.addImage(absPath)
    } catch (error) {
      this.warn(`图片处理失败：${toPosix(path.relative(this.ctx.vaultDir, absPath))} (${error.message})`)
      return `<p style="margin:1em 0;padding:10px 12px;border:1px solid ${COLORS.lightgray};background:${COLORS.card};color:${COLORS.gray};font-size:13px;text-align:center;">[图片处理失败：${escapeHtml(path.basename(absPath))}]</p>`
    }
    this.recordBodyImage(item, { alt, inline: false, widthHint, url: coverMeta.url, context: coverMeta.context })
    return this.renderImageHtml(item, alt, widthHint, false)
  }

  async imageInline(absPath, alt, widthHint, coverMeta = {}) {
    let item
    try {
      item = await this.mediaStore.addImage(absPath)
    } catch (error) {
      this.warn(`图片处理失败：${toPosix(path.relative(this.ctx.vaultDir, absPath))} (${error.message})`)
      return `<span style="color:${COLORS.gray};">[图片处理失败：${escapeHtml(path.basename(absPath))}]</span>`
    }
    this.recordBodyImage(item, { alt, inline: true, widthHint, url: coverMeta.url, context: coverMeta.context })
    return this.renderImageHtml(item, alt, widthHint, true)
  }

  async imageFromUrl(node, inline, ctx) {
    const url = node.url || ""
    const context = this.consumeImageContext(url)
    if (url.startsWith("wxasset://")) {
      const ref = this.assetRefs.get(url.slice("wxasset://".length))
      if (!ref) {
        this.warn(`未解析的图片引用：${url}`)
        return `<span style="color:${COLORS.gray};">[图片缺失]</span>`
      }
      const numeric = /^(\d+)(?:x(\d+))?$/.exec(ref.alt || "")
      const widthHint = numeric ? Math.min(Number(numeric[1]), 1200) : null
      const alt = numeric ? "" : node.alt || ref.alt || ""
      const coverMeta = { url: ref.absPath, context }
      return inline
        ? this.imageInline(ref.absPath, alt, widthHint, coverMeta)
        : this.imageBlock(ref.absPath, alt, widthHint, coverMeta)
    }
    if (/^https?:\/\//i.test(url)) {
      const rawAlt = node.alt || ""
      const numeric = /^(\d+)(?:x(\d+))?$/.exec(rawAlt)
      const widthHint = numeric ? Math.min(Number(numeric[1]), 1200) : null
      const alt = numeric ? "" : rawAlt
      try {
        const item = await this.mediaStore.addRemoteImage(url)
        this.recordBodyImage(item, { alt, inline, widthHint, url, context })
        return this.renderImageHtml(item, alt, widthHint, inline)
      } catch (error) {
        this.warn(`外链图片下载失败：${url} (${error.message})`)
        return inline
          ? `<span style="color:${COLORS.gray};">[外链图片]</span>`
          : `<p style="margin:1em 0;padding:10px 12px;border:1px solid ${COLORS.lightgray};background:${COLORS.card};color:${COLORS.gray};font-size:13px;text-align:center;">[外链图片下载失败：${escapeHtml(url)}]</p>`
      }
    }
    const absPath = resolveAssetPath(decodeURIComponent(url), this.note, ctx)
    if (!absPath) {
      this.warn(`图片缺失：${url}`)
      return `<span style="color:${COLORS.gray};">[图片缺失：${escapeHtml(url)}]</span>`
    }
    const rawAlt = node.alt || ""
    const numeric = /^(\d+)(?:x(\d+))?$/.exec(rawAlt)
    const widthHint = numeric ? Math.min(Number(numeric[1]), 1200) : null
    const alt = numeric ? "" : rawAlt
    const coverMeta = { url: absPath, context }
    return inline
      ? this.imageInline(absPath, alt, widthHint, coverMeta)
      : this.imageBlock(absPath, alt, widthHint, coverMeta)
  }

  async mathNode(tex, display, ctx) {
    const clean = String(tex || "").trim()
    if (!clean) return ""
    if (!display) {
      const simple = simpleInlineMath(clean)
      if (simple) return simple
    }
    let item
    try {
      item = await this.mediaStore.addMath(clean, Boolean(display))
    } catch (error) {
      this.warn(`公式渲染失败：${clean.slice(0, 80).replace(/\s+/g, " ")} (${error.message})`)
      const raw = display ? `$$${clean}$$` : `$${clean}$`
      return `<code style="font-family:${CODE_FONT};font-size:0.86em;background:#f1ebdd;padding:1px 4px;border-radius:2px;color:${COLORS.secondary};">${escapeHtml(raw)}</code>`
    }
    this.ctx.usedMedia.add(item.key)
    const width = Math.max(1, Math.round((item.cssWidth || 0) * 100) / 100)
    const alt = escapeHtml(clean.replace(/\s+/g, " ").slice(0, 80))
    if (display) {
      return `<section style="margin:0.5em 0;padding:0.5em 0;text-align:center;max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;"><img src="wxmedia://${item.key}" alt="${alt}" style="display:inline-block;max-width:100%;height:auto;width:${width}px;vertical-align:middle;"/></section>`
    }
    return `<img src="wxmedia://${item.key}" alt="${alt}" style="display:inline-block;vertical-align:middle;width:${width}px;max-width:100%;height:auto;margin:0 1px;"/>`
  }

  async renderChildren(children, ctx) {
    const out = []
    for (const child of children || []) out.push(await this.renderNode(child, ctx))
    return out.filter((part) => part !== "").join("")
  }

  async renderInlineChildren(children, ctx) {
    const out = []
    for (const child of children || []) out.push(await this.renderNode(child, { ...ctx, inline: true }))
    return out.filter((part) => part !== "").join("")
  }

  async renderNode(node, ctx = {}) {
    if (!node) return ""
    switch (node.type) {
      case "text":
        return escapeHtml(node.value)
      case "html":
        return escapeHtml(node.value)
      case "break":
        return "<br/>"
      case "strong":
        return `<strong style="color:${ACCENT};font-weight:bold;font-size:inherit;">${await this.renderInlineChildren(node.children, ctx)}</strong>`
      case "emphasis":
        return `<em style="font-style:italic;">${await this.renderInlineChildren(node.children, ctx)}</em>`
      case "delete":
        return `<del>${await this.renderInlineChildren(node.children, ctx)}</del>`
      case "inlineCode":
        return this.renderInlineCode(node.value)
      case "inlineMath":
        return this.mathNode(node.value, false, ctx)
      case "math":
        return this.mathNode(node.value, true, ctx)
      case "heading":
        return this.renderHeading(node, ctx)
      case "paragraph":
        return this.renderParagraph(node, ctx)
      case "image":
        return this.imageFromUrl(node, Boolean(ctx.inline), ctx)
      case "link":
        return this.renderLink(node, ctx)
      case "list":
        return this.renderList(node, ctx)
      case "listItem":
        return this.renderListItem(node, ctx)
      case "blockquote":
        return this.renderBlockquote(node, ctx)
      case "table":
        return this.renderTableWrapper(node)
      case "tableRow":
      case "tableCell":
        return this.renderInlineChildren(node.children, ctx)
      case "code":
        return this.renderCodeBlock(node.value)
      case "thematicBreak":
        return `<hr style="border-style:solid;border-width:2px 0 0;border-color:rgba(0,0,0,0.1);-webkit-transform-origin:0 0;-webkit-transform:scale(1,0.5);transform-origin:0 0;transform:scale(1,0.5);height:0.4em;margin:1.5em 0;"/>`
      default:
        if (node.children) return this.renderChildren(node.children, ctx)
        if (typeof node.value === "string") return escapeHtml(node.value)
        return ""
    }
  }

  renderInlineCode(value) {
    return `<code style="font-family:${CODE_FONT};font-size:90%;color:${ACCENT};background:rgba(7,193,96,0.08);padding:3px 5px;border-radius:4px;border:1px solid rgba(7,193,96,0.2);">${escapeHtml(value)}</code>`
  }

  async renderHeading(node, ctx) {
    const depth = Math.min(Math.max(node.depth || 2, 1), 6)
    const tag = `h${depth}`
    const styles = {
      1: `margin:1.5em 0 1em;padding-bottom:0.3em;font-size:21px;font-weight:bold;line-height:1.45;color:#3f3f3f;border-bottom:2px solid ${ACCENT};`,
      2: `display:block;padding:0 0.2em;margin:4em auto 2em;color:#ffffff;background:${ACCENT};font-size:19.2px;font-weight:bold;text-align:center;width:fit-content;max-width:100%;box-sizing:border-box;white-space:normal;word-break:break-word;line-height:1.75;`,
      3: `padding-left:8px;border-left:3px solid ${ACCENT};margin:2em 8px 0.75em 0;color:#3f3f3f;font-size:17.6px;font-weight:bold;line-height:1.2;`,
      4: `margin:2em 8px 0.5em;color:${ACCENT};font-size:16px;font-weight:bold;`,
      5: `margin:1.5em 8px 0.5em;color:${ACCENT};font-size:16px;font-weight:bold;`,
      6: `margin:1.2em 8px 0.5em;color:${ACCENT};font-size:15px;font-weight:bold;`,
    }
    return `<${tag} style="${styles[depth]}">${await this.renderInlineChildren(node.children, { ...ctx, inline: true })}</${tag}>`
  }

  async renderParagraph(node, ctx) {
    const meaningful = (node.children || []).filter((child) => !(child.type === "text" && !child.value.trim()))
    if (meaningful.length === 1 && meaningful[0].type === "image") {
      return this.imageFromUrl(meaningful[0], false, ctx)
    }
    const margin = ctx.compact ? "0.1em 0" : "0 0 1em"
    return `<p style="margin:${margin};">${await this.renderInlineChildren(node.children, ctx)}</p>`
  }

  async renderLink(node, ctx) {
    const url = node.url || ""
    const label = await this.renderInlineChildren(node.children, ctx)
    const linkStyle = `color:${LINK_COLOR};text-decoration:none;`
    if (url.startsWith("wxlink://")) {
      const ref = this.linkRefs.get(url.slice("wxlink://".length))
      if (!ref) return `<span style="color:${LINK_COLOR};border-bottom:1px dashed rgba(87,107,149,0.4);">${label || escapeHtml(ref?.label || "")}</span>`
      const targetNote = this.ctx.noteIndex.resolve(ref.target, this.note)
      const text = label || escapeHtml(ref.label || ref.target)
      if (!targetNote) {
        this.warn(`未找到内部链接目标：${ref.target}`)
        return `<span style="color:${LINK_COLOR};border-bottom:1px dashed rgba(87,107,149,0.4);">${text}</span>`
      }
      const href = siteUrlForNote(targetNote, this.ctx.siteBase)
      return `<a href="${escapeHtml(href)}" style="${linkStyle}">${text}</a>`
    }
    if (/^https?:\/\//i.test(url)) {
      return `<a href="${escapeHtml(url)}" style="${linkStyle}">${label}</a>`
    }
    if (url.startsWith("wxasset://")) {
      return label
    }
    const decoded = (() => {
      try {
        return decodeURIComponent(url)
      } catch {
        return url
      }
    })()
    if (!url || url.startsWith("#")) return label
    const relCandidate = path.posix
      .normalize(path.posix.join(path.posix.dirname(this.note.relPath), decoded))
      .replace(/\.md$/i, "")
    const targetNote = this.ctx.noteIndex.byPath.get(relCandidate)
    if (targetNote) {
      return `<a href="${escapeHtml(siteUrlForNote(targetNote, this.ctx.siteBase))}" style="${linkStyle}">${label || escapeHtml(decoded)}</a>`
    }
    return `<span style="color:${LINK_COLOR};border-bottom:1px dashed rgba(87,107,149,0.4);">${label}</span>`
  }

  async renderList(node, ctx) {
    const ordered = node.ordered === true
    const tag = ordered ? "ol" : "ul"
    const startAttr = ordered && node.start && node.start !== 1 ? ` start="${node.start}"` : ""
    const style = `margin:0.5em 0;padding-left:1em;margin-left:0;list-style-type:${ordered ? "decimal" : "circle"};color:#3f3f3f;`
    const items = []
    for (const item of node.children || []) items.push(await this.renderListItem(item, ctx))
    return `<${tag}${startAttr} style="${style}">${items.join("")}</${tag}>`
  }

  async renderListItem(node, ctx) {
    let prefix = ""
    let listStyle = ""
    if (node.checked === true || node.checked === false) {
      prefix = node.checked
        ? `<span style="color:${ACCENT};font-weight:600;">☑</span> `
        : `<span style="color:${COLORS.gray};">☐</span> `
      listStyle = "list-style-type:none;margin-left:-1.2em;"
    }
    const content = await this.renderChildren(node.children, { ...ctx, compact: true, inListItem: true })
    return `<li style="display:block;margin:0.2em 8px;color:#3f3f3f;${listStyle}">${prefix}${content}</li>`
  }

  async renderBlockquote(node, ctx) {
    const parsed = analyzeCallout(node)
    const info = parsed?.info
    const children = parsed ? parsed.children : node.children || []
    const boxStyle = `font-style:normal;padding:1em;border-left:4px solid ${ACCENT};border-radius:6px;color:#3f3f3f;background:#f7f7f7;margin:0 0 1em 0;`
    const body = await this.renderChildren(children, { ...ctx, compact: true })
    if (info) {
      const title = escapeHtml(info.title)
      const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16" overflow="visible" style="fill:${CALLOUT_TITLE_COLOR};margin-right:0.25em;flex:none;"><path d="M5.75 1a.75.75 0 0 0-.75.75v.5c0 .414.336.75.75.75h4.5a.75.75 0 0 0 .75-.75v-.5a.75.75 0 0 0-.75-.75Zm4.5-1.5a2.25 2.25 0 0 1 2.122 1.5H13a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V3a2 2 0 0 1 2-2h.628A2.25 2.25 0 0 1 5.75-.5ZM3.5 3v10a.5.5 0 0 0 .5.5h8a.5.5 0 0 0 .5-.5V3a.5.5 0 0 0-.5-.5h-8a.5.5 0 0 0-.5.5Z" fill="currentColor" stroke="none"/></svg>`
      return `<section style="${boxStyle}"><p style="display:flex;align-items:center;margin:0 0 0.5em 0;font-size:1em;letter-spacing:0.1em;color:${CALLOUT_TITLE_COLOR};">${icon}<span style="color:${CALLOUT_TITLE_COLOR};font-weight:bold;">${title}</span></p>${body}</section>`
    }
    return `<section style="${boxStyle}">${body}</section>`
  }

  async renderTableWrapper(node, rowsSlice = null) {
    return `<section style="margin:1.2em 0;max-width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;">${await this.renderTable(node, rowsSlice)}</section>`
  }

  async renderTable(node, rowsSlice = null) {
    const rows = rowsSlice || node.children || []
    if (rows.length === 0) return ""
    const aligns = node.align || []
    const head = rows[0]
    const body = rows.slice(1)
    const cellBase = `border:1px solid rgba(63,63,63,0.15);padding:0.25em 0.5em;color:#3f3f3f;word-break:keep-all;`
    const headCells = []
    for (let index = 0; index < (head.children || []).length; index += 1) {
      const cell = head.children[index]
      const content = await this.renderInlineChildren(cell.children || [], { inline: true })
      const align = getAlign(index, aligns)
      headCells.push(
        `<th align="${align}" style="${cellBase}background:rgba(63,63,63,0.05);text-align:${align};font-weight:bold;">${content}</th>`,
      )
    }
    const ths = headCells.join("")
    const bodyRows = []
    for (const row of body) {
      const tds = []
      for (let index = 0; index < (row.children || []).length; index += 1) {
        const cell = row.children[index]
        const content = await this.renderInlineChildren(cell.children || [], { inline: true })
        const align = getAlign(index, aligns)
        tds.push(`<td align="${align}" style="${cellBase}text-align:${align};">${content}</td>`)
      }
      bodyRows.push(`<tr>${tds.join("")}</tr>`)
    }
    return `<table style="color:#3f3f3f;border-collapse:collapse;min-width:100%;width:100%;margin-top:0;">${
      head ? `<thead><tr>${ths}</tr></thead>` : ""
    }<tbody>${bodyRows.join("")}</tbody></table>`
  }

  renderCodeBlock(value, language = "") {
    const code = escapeHtml(value)
    const dot = (color) =>
      `<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${color};margin-right:5px;"></span>`
    return `<pre style="color:#c9d1d9;background:#0d1117;font-size:90%;overflow-x:auto;border-radius:8px;line-height:1.5;margin:10px 8px;padding:0 0 0.5em;"><span style="display:flex;align-items:center;padding:10px 14px 0;">${dot("#ed6c60")}${dot("#f7c151")}${dot("#64c856")}</span><code style="display:block;padding:0.5em 1em 1em;overflow-x:auto;text-indent:0;color:inherit;background:none;white-space:pre;margin:0;font-family:${CODE_FONT};font-size:13px;line-height:1.5;border:none;">${code}</code></pre>`
  }

  codeBlockParts(node, limit) {
    const rawLines = String(node.value || "").split("\n")
    const overhead = 450
    const maxContent = Math.max(500, limit - overhead)
    const parts = []
    let current = []
    let currentLen = 0
    const flush = () => {
      if (current.length === 0) return
      parts.push(this.renderCodeBlock(current.join("\n"), node.lang || ""))
      current = []
      currentLen = 0
    }
    for (const line of rawLines) {
      const piece = `${line}\n`
      const escapedPieceLen = piece.length + (piece.match(/[&<>"]/g)?.length || 0) * 4
      if (escapedPieceLen > maxContent) {
        flush()
        let remaining = line
        while (remaining.length > 0) {
          let take = Math.min(remaining.length, Math.floor(maxContent * 0.85))
          let chunk = remaining.slice(0, take)
          while (chunk.length > 100 && chunk.length + (chunk.match(/[&<>"]/g)?.length || 0) * 4 > maxContent) {
            take = Math.floor(take * 0.85)
            chunk = remaining.slice(0, take)
          }
          parts.push(this.renderCodeBlock(chunk, node.lang || ""))
          remaining = remaining.slice(chunk.length)
        }
        continue
      }
      if (current.length > 0 && currentLen + escapedPieceLen > maxContent) flush()
      current.push(line)
      currentLen += escapedPieceLen
    }
    flush()
    return parts.length > 0 ? parts : []
  }

  async tableParts(node, limit) {
    const full = await this.renderTableWrapper(node)
    if (estimateLength(full) <= limit) return [full]
    const rows = node.children || []
    const head = rows[0]
    const body = rows.slice(1)
    if (!head || body.length === 0) return [full]
    const parts = []
    let chunk = []
    let chunkLen = estimateLength(await this.renderTableWrapper(node, [head]))
    const baseOverhead = chunkLen + 100
    const flush = async () => {
      if (chunk.length === 0) return
      parts.push(await this.renderTableWrapper(node, [head, ...chunk]))
      chunk = []
      chunkLen = baseOverhead
    }
    for (const row of body) {
      const rowLen = estimateLength(await this.renderTable(node, [row]))
      if (chunk.length > 0 && chunkLen + rowLen > limit) await flush()
      chunk.push(row)
      chunkLen += rowLen
    }
    await flush()
    return parts.length > 0 ? parts : [full]
  }

  async renderListParts(node, ctx, limit) {
    const full = await this.renderNode(node, ctx)
    if (estimateLength(full) <= limit) return [full]
    const ordered = node.ordered === true
    const tag = ordered ? "ol" : "ul"
    const style = `margin:${ctx.compact ? "0.3em 0" : "0.5em 0 1.05em"};padding-left:1.4em;list-style-type:${ordered ? "decimal" : "disc"};`
    const parts = []
    let items = []
    let currentLen = 300
    const flush = () => {
      if (items.length === 0) return
      parts.push(`<${tag} style="${style}">${items.join("")}</${tag}>`)
      items = []
      currentLen = 300
    }
    for (const item of node.children || []) {
      const html = await this.renderListItem(item, ctx)
      const len = estimateLength(html)
      if (items.length > 0 && currentLen + len > limit) flush()
      items.push(html)
      currentLen += len
    }
    flush()
    return parts.length > 0 ? parts : [full]
  }

  async renderTopLevelBlocks(node, ctx, limit) {
    if (node.type === "code") return this.codeBlockParts(node, limit)
    if (node.type === "table") return this.tableParts(node, limit)
    if (node.type === "list") return this.renderListParts(node, ctx, limit)
    const html = await this.renderNode(node, ctx)
    if (!html) return []
    if (estimateLength(html) <= limit) return [html]
    // Oversized non-splittable top-level node: keep it as one block so the packer reports the failure clearly.
    return [html]
  }

  extractDigest(root) {
    const paragraphs = []
    let summaryText = ""
    let noteText = ""
    let previousWasImage = false
    const walkNode = (node) => {
      if (!node) return
      if (node.type === "blockquote") {
        const parsed = analyzeCallout(node)
        if (parsed) {
          const parts = []
          for (const child of parsed.children) {
            const text = mdastToString(child, { includeImageAlt: false }).trim()
            if (text) parts.push(text)
          }
          const body = parts.join(" ")
          if (body) {
            if (parsed.info.type === "summary" || parsed.info.rawType === "总结") summaryText = body
            else if (!noteText) noteText = body
          }
          return
        }
      }
      if (node.type === "paragraph") {
        const onlyImage = (node.children || []).every(
          (child) => child.type === "image" || (child.type === "text" && !child.value.trim()),
        )
        if (onlyImage) {
          previousWasImage = true
          return
        }
        const text = mdastToString(node, { includeImageAlt: false }).trim()
        const looksLikeCaption = previousWasImage && text.length < 80
        previousWasImage = false
        if (text && !looksLikeCaption && !/^!\[/.test(text)) paragraphs.push(text)
        return
      }
      if (node.type === "image") {
        previousWasImage = true
        return
      }
      if (node.children) for (const child of node.children) walkNode(child)
    }
    walkNode(root)
    const candidate = summaryText || noteText || paragraphs.find((text) => text.length >= 8) || paragraphs[0] || ""
    const collapsed = candidate.replace(/\s+/g, " ").trim()
    return makeDigest(collapsed)
  }

  renderMetaHtml() {
    const fm = this.note.frontmatter || {}
    const rawAuthors = Array.isArray(fm.authors) ? fm.authors : [fm.authors]
    const authors = rawAuthors.map(textField).filter(Boolean)
    const venue = textField(fm.venue) || textField(fm.来源)
    const year = textField(fm.year) || textField(fm.年份)
    const method = textField(fm.method_name)
    const affiliation = textField(fm.机构)
    const paperUrl = textField(fm.论文链接) || textField(fm.url)
    const codeUrl = textField(fm.Code) || textField(fm.code)
    const category = this.note.categoryForMeta || ""
    if (
      authors.length === 0 &&
      !venue &&
      !year &&
      !method &&
      !affiliation &&
      !paperUrl &&
      !codeUrl
    ) {
      return ""
    }
    const headParts = []
    if (method) {
      headParts.push(`<span style="display:inline-block;font-family:${CODE_FONT};font-size:11px;letter-spacing:0.08em;text-transform:uppercase;color:${COLORS.secondary};border:1px solid rgba(127,43,43,0.35);background:rgba(127,43,43,0.05);padding:1px 7px;border-radius:2px;margin-right:6px;">${escapeHtml(method)}</span>`)
    }
    if (category) {
      headParts.push(`<span style="display:inline-block;font-family:${CODE_FONT};font-size:11px;letter-spacing:0.04em;color:${COLORS.tertiary};border:1px solid ${COLORS.lightgray};padding:1px 7px;border-radius:2px;">${escapeHtml(category)}</span>`)
    }
    const lines = []
    lines.push(`<section style="margin:0 0 16px;padding:13px 15px;border:1px solid ${COLORS.lightgray};border-radius:2px;background:${COLORS.card};">
      ${headParts.length > 0 ? `<p style="margin:0 0 7px;line-height:1.7;">${headParts.join("")}</p>` : ""}
      ${authors.length > 0 ? `<p style="margin:0 0 4px;font-size:15px;line-height:1.65;color:${COLORS.darkgray};">${escapeHtml(authors.join(" · "))}</p>` : ""}
      ${affiliation ? `<p style="margin:0;font-size:13px;line-height:1.65;letter-spacing:0.02em;color:${COLORS.gray};">${escapeHtml(affiliation)}</p>` : ""}
      ${venue || year || paperUrl || codeUrl ? `<p style="margin:8px 0 0;padding-top:7px;border-top:1px solid ${COLORS.lightgray};font-family:${CODE_FONT};font-size:12px;line-height:1.85;color:${COLORS.gray};">${[
        venue || year ? `发表：<span style="color:${COLORS.darkgray};">${escapeHtml(formatVenueYear(venue, year))}</span>` : "",
        paperUrl ? `<a href="${escapeHtml(paperUrl)}" style="color:${COLORS.secondary};text-decoration:none;border-bottom:1px solid rgba(127,43,43,0.32);">原文 ↗</a>` : "",
        codeUrl ? `<a href="${escapeHtml(codeUrl)}" style="color:${COLORS.secondary};text-decoration:none;border-bottom:1px solid rgba(127,43,43,0.32);">代码 ↗</a>` : "",
      ].filter(Boolean).join("　")}</p>` : ""}
    </section>`)
    return lines.join("")
  }

  renderTagsHtml() {
    const tags = normalizeTagList(this.note.frontmatter?.tags)
    if (tags.length === 0) return ""
    const spans = tags
      .map(
        (tag) =>
          `<span style="display:inline-block;margin:0 4px 5px;font-family:${CODE_FONT};font-size:12px;letter-spacing:0.03em;color:${COLORS.tertiary};border:1px solid ${COLORS.lightgray};padding:2px 7px;border-radius:2px;background:rgba(255,253,248,0.55);">${escapeHtml(tag)}</span>`,
      )
      .join("")
    return `<p style="margin:0 0 20px;text-align:center;line-height:1.8;">${spans}</p>`
  }

  async renderArticle() {
    const note = this.note
    const contentInfo = rewriteWikiSyntax(note.content, note, this.ctx)
    this.assetRefs = contentInfo.assets
    this.linkRefs = contentInfo.links
    this.imageContexts = imageContextsFromMarkdown(contentInfo.markdown)
    this.bodyImageCandidates = []
    this.bodyImageKeys = new Set()
    for (const target of contentInfo.missing) this.warn(`图片缺失：${target}`)

    const tree = unified()
      .use(remarkParse)
      .use(remarkGfm)
      .use(remarkMath)
      .parse(normalizeMultilineMath(contentInfo.markdown))

    const digest = this.extractDigest(tree)
    const firstPrefix = ""
    const siteUrl = this.currentSiteUrl
    const footer = `<p style="margin:30px 0 0;text-align:center;font-size:12px;line-height:1.8;color:${COLORS.gray};">CodeCat's 科研笔记 · <a href="${escapeHtml(siteUrl)}" style="color:${LINK_COLOR};text-decoration:none;">阅读原文 ↗</a></p>`
    const contentOpen = `<section style="font-family:${BODY_FONT};font-size:16px;line-height:1.75;color:#3f3f3f;text-align:left;letter-spacing:normal;">`
    const wrapContent = ({ open = contentOpen, prefix = firstPrefix, blocks = [], extra = "" } = {}) =>
      `${open}${prefix}${blocks.join("")}${extra}${footer}</section>`

    const blocks = []
    for (const node of tree.children || []) {
      if (node.type === "yaml" || node.type === "definition") continue
      const rendered = await this.renderTopLevelBlocks(node, {}, Infinity)
      for (const block of rendered) {
        if (block && block.trim()) blocks.push(block)
      }
    }
    if (blocks.length > 0) {
      blocks[0] = blocks[0].replace("margin:4em auto 2em;", "margin:0 auto 2em;")
    }

    const contentTokens = wrapContent({ blocks })
    const contentMode = "full"
    const omittedBlocks = 0
    const categoryLabel = note.categoryForCover
    const coverVenue = textField(note.frontmatter?.venue) || textField(note.frontmatter?.来源)
    const coverYear = textField(note.frontmatter?.year) || textField(note.frontmatter?.年份)
    const subtitleParts = [
      textField(note.frontmatter?.method_name),
      formatVenueYear(coverVenue, coverYear),
    ]
    const subtitle = subtitleParts.filter(Boolean).join(" · ") || "论文精读 · 方法梳理 · 概念沉淀"
    const coverChoice = this.chooseCoverImage()
    let cover
    let coverInfo
    if (coverChoice) {
      cover = await this.mediaStore.addCoverFromImage(coverChoice.item)
      coverInfo = {
        source: "body-image",
        bodyKey: coverChoice.item.key,
        alt: coverChoice.alt,
        sourcePath: coverChoice.source,
        width: coverChoice.item.width,
        height: coverChoice.item.height,
        score: coverChoice.score,
        reason: coverChoice.reason,
      }
    } else {
      cover = await this.mediaStore.addCover({
        title: note.title,
        category: categoryLabel,
        subtitle,
      })
      coverInfo = {
        source: "generated",
        reason: "正文无可用图片",
      }
    }
    this.ctx.usedMedia.add(cover.key)
    const collection = collectionMetaForRelPath(note.relPath)

    const parts = [
      {
        index: 0,
        title: makeArticleTitle(note.wechatTitle, 0, 1),
        contentTokens,
        isFirst: true,
        mode: contentMode,
        omittedBlocks,
      },
    ]

    return {
      key: note.relPath,
      relPath: note.relPath,
      title: note.wechatTitle,
      category: categoryLabel,
      categoryForMeta: note.categoryForMeta,
      collectionPath: collection.path,
      collectionName: collection.name,
      siteUrl,
      digest,
      coverKey: cover.key,
      coverInfo,
      parts,
      warnings: this.warnings,
    }
  }
}

export async function buildArticles(options = {}) {
  const siteDir = options.siteDir || path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")
  const vaultDir = options.vaultDir || path.resolve(siteDir, "..")
  const papersDir = path.join(vaultDir, "Papers")
  const picDir = path.join(vaultDir, "Pic")
  const cacheDir = options.cacheDir || path.join(siteDir, ".wechat-cache")
  const siteBase = options.siteBase || DEFAULT_SITE_BASE
  const includeMocs = Boolean(options.includeMocs)
  const filter = options.match ? String(options.match).toLowerCase() : ""
  const limit = options.limit ? Number(options.limit) : 0

  const markdownFiles = walk(papersDir).filter((file) => file.toLowerCase().endsWith(".md"))
  const imageFiles = [...walk(papersDir), ...walk(picDir)].filter((file) =>
    IMAGE_EXTS.has(path.extname(file).toLowerCase()),
  )
  const imagesByBasename = new Map()
  for (const file of imageFiles) {
    const key = path.basename(file)
    if (!imagesByBasename.has(key)) imagesByBasename.set(key, file)
  }

  const noteIndex = buildNoteIndex(markdownFiles, vaultDir)
  const allNotes = []
  for (const absPath of markdownFiles) {
    const raw = fs.readFileSync(absPath, "utf8")
    let parsed
    try {
      parsed = matter(raw)
    } catch (error) {
      throw new Error(`无法解析 frontmatter：${toPosix(path.relative(vaultDir, absPath))} (${error.message})`)
    }
    const fm = parsed.data || {}
    if (fm.generated_by && !includeMocs) continue
    const relPath = toPosix(path.relative(vaultDir, absPath))
    const relToPapers = relPath.replace(/^Papers\//, "")
    const segments = relToPapers.split("/")
    if (segments[0] === "_概念") continue
    const isConcept = false
    const categoryRaw = segments.length > 1 ? segments[0] : ""
    const basename = path.basename(relPath, ".md")
    const title = textField(fm.title) || basename
    const categoryForMeta = !isConcept && categoryRaw && categoryRaw !== "assets" ? categoryRaw : ""
    const categoryForCover = isConcept ? "概念笔记" : categoryRaw || "科研笔记"
    const note = {
      absPath,
      relPath,
      basename,
      title,
      content: parsed.content,
      frontmatter: fm,
      categoryForMeta,
      categoryForCover,
    }
    note.wechatTitle = resolveWechatTitle(note)
    allNotes.push(note)
  }

  let selected = allNotes
  if (filter) {
    selected = selected.filter(
      (note) =>
        note.relPath.toLowerCase().includes(filter) ||
        note.title.toLowerCase().includes(filter) ||
        note.basename.toLowerCase().includes(filter),
    )
  }
  selected.sort((a, b) => {
    const collectionA = collectionMetaForRelPath(a.relPath).path
    const collectionB = collectionMetaForRelPath(b.relPath).path
    return (
      collectionSortKey(collectionA).localeCompare(collectionSortKey(collectionB), "zh-CN") ||
      a.relPath.localeCompare(b.relPath, "zh-CN")
    )
  })
  if (limit > 0) selected = selected.slice(0, limit)

  const mediaStore = options.mediaStore || new MediaStore(cacheDir)
  const usedMedia = new Set()
  const ctx = {
    vaultDir,
    papersDir,
    picDir,
    siteBase,
    noteIndex,
    imagesByBasename,
    usedMedia,
  }

  const articles = []
  const allWarnings = []
  for (const note of selected) {
    const renderer = new ArticleRenderer({ note, ctx, mediaStore })
    const article = await renderer.renderArticle()
    article.warnings = renderer.warnings
    if (article.warnings.length > 0) {
      allWarnings.push({ relPath: note.relPath, warnings: article.warnings })
    }
    articles.push(article)
  }

  return {
    articles,
    mediaStore,
    usedMedia,
    warnings: allWarnings,
    stats: {
      scannedNotes: allNotes.length,
      selectedNotes: selected.length,
      skippedGenerated: markdownFiles.length - allNotes.length,
    },
  }
}

export async function materializeArticles(articles, mediaStore, resolveUrl) {
  const urlMap = new Map()
  for (const item of mediaStore.descriptors()) {
    if (!resolveUrl) continue
    const url = await resolveUrl(item)
    if (!url) continue
    urlMap.set(item.key, url)
  }
  const replaceTokens = (html) =>
    html.replace(TOKEN_RE, (match) => {
      const key = match.slice("wxmedia://".length)
      return urlMap.get(key) ?? match
    })

  for (const article of articles) {
    for (const part of article.parts) {
      const content = replaceTokens(part.contentTokens)
      if (TOKEN_RE.test(content)) {
        TOKEN_RE.lastIndex = 0
        throw new Error(`存在未解析的图片/公式素材：${article.relPath} 第 ${part.index + 1} 部分`)
      }
      TOKEN_RE.lastIndex = 0
      const bytes = Buffer.byteLength(content, "utf8")
      part.content = content
      part.chars = content.length
      part.bytes = bytes
    }
  }
  return articles
}

function previewPageHtml({ article, part, content, coverUrl, totalParts, articleIndex }) {
  const navigation =
    totalParts > 1
      ? `<div style="margin:0 0 16px;font-family:${CODE_FONT};font-size:12px;color:${COLORS.gray};">第 ${part.index + 1} / ${totalParts} 篇 · ${escapeHtml(part.title)}</div>`
      : ""
  const coverHtml = coverUrl
    ? `<img src="${escapeHtml(coverUrl)}" alt="cover" style="display:block;width:100%;height:auto;border:1px solid ${COLORS.lightgray};border-radius:2px;margin:0 0 14px;"/>`
    : ""
  const coverInfo = article.coverInfo
  const coverInfoHtml =
    coverInfo?.source === "body-image"
      ? `<div>封面来源：正文图片 <code>${escapeHtml(coverInfo.sourcePath || "")}</code>（${escapeHtml(coverInfo.width)}×${escapeHtml(coverInfo.height)}，评分 ${escapeHtml(coverInfo.score)}，${escapeHtml(coverInfo.reason)}）</div>`
      : `<div>封面来源：自动生成标题卡（${escapeHtml(coverInfo?.reason || "正文无图片")}）</div>`
  const warningsHtml =
    article.warnings.length > 0
      ? `<section style="margin:20px 0;padding:12px 14px;border:1px solid #e6b8b0;background:#fbefec;color:#7f2b2b;font-size:13px;line-height:1.7;"><strong>转换警告</strong><br/>${article.warnings.map((w) => escapeHtml(w)).join("<br/>")}</section>`
      : ""
  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>${escapeHtml(part.title)} · 公众号预览</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #f5f5f5; color: #3f3f3f; font-family: ${BODY_FONT}; }
  .shell { max-width: 760px; margin: 0 auto; padding: 28px 18px 60px; }
  .debug { background: #ffffff; border: 1px dashed #d9d9d9; border-radius: 4px; padding: 14px 16px; margin-bottom: 18px; font-size: 13px; line-height: 1.75; }
  .debug h1 { margin: 0 0 8px; font-size: 18px; color: #3f3f3f; }
  .debug .cover { max-width: 420px; margin: 10px 0; border: 1px solid #e5e5e5; display: block; }
  .debug code { font-family: ${CODE_FONT}; color: ${ACCENT}; }
  .wx-card { background: #ffffff; border-radius: 6px; box-shadow: 0 8px 28px rgba(0,0,0,0.08); padding: 26px 22px 34px; }
  .wx-title { margin: 0 0 8px; font-family: ${BODY_FONT}; font-size: 24px; font-weight: 700; line-height: 1.4; color: #3f3f3f; }
  .wx-meta { color: #8c8c8c; font-size: 13px; margin-bottom: 18px; }
  .wx-content { font-family: ${BODY_FONT}; }
  .wx-content a { word-break: break-all; }
  @media (max-width: 600px) { .wx-card { padding: 20px 16px 28px; } }
</style>
</head>
<body>
<div class="shell">
  <div class="debug">
    <h1>公众号草稿预览（离线）</h1>
    <div>文章：<code>${escapeHtml(article.relPath)}</code></div>
    <div>公众号标题：<code>${escapeHtml(part.title)}</code>（${part.title.length}/32 字）</div>
    <div>摘要（${article.digest.length}/120 字）：${escapeHtml(article.digest || "（无，公众号默认抓取正文前 54 字）")}</div>
    <div>原文链接：<code>${escapeHtml(article.siteUrl)}</code></div>
    <div>正文字符数：${content.length} · ${Buffer.byteLength(content, "utf8")} 字节</div>
    <div>文章序号：${String(articleIndex + 1).padStart(3, "0")} · 单篇完整</div>
    ${coverInfoHtml}
    ${coverHtml}
  </div>
  ${warningsHtml}
  <div class="wx-card">
    <h1 class="wx-title">${escapeHtml(part.title)}</h1>
    <div class="wx-meta">CodeCat's 科研笔记</div>
    ${navigation}
    <div class="wx-content">${content}</div>
  </div>
</div>
</body>
</html>`
}

export async function writePreview({ articles, mediaStore, usedMedia, outDir, cacheDir }) {
  const pagesDir = path.join(outDir, "pages")
  const assetsDir = path.join(outDir, "assets")
  fs.rmSync(pagesDir, { recursive: true, force: true })
  fs.rmSync(assetsDir, { recursive: true, force: true })
  fs.mkdirSync(pagesDir, { recursive: true })
  fs.mkdirSync(assetsDir, { recursive: true })

  const previewUrlMap = new Map()
  for (const item of mediaStore.descriptors()) {
    if (usedMedia && !usedMedia.has(item.key)) continue
    const dest = path.join(assetsDir, `${item.key}.${item.ext}`)
    fs.copyFileSync(item.filePath, dest)
    previewUrlMap.set(item.key, `../assets/${item.key}.${item.ext}`)
  }

  await materializeArticles(articles, mediaStore, async (item) => previewUrlMap.get(item.key) || null)

  const manifestArticles = []
  const indexItems = []
  let totalParts = 0
  let totalChars = 0
  for (let i = 0; i < articles.length; i += 1) {
    const article = articles[i]
    const files = []
    for (const part of article.parts) {
      const fileBase = `note-${String(i + 1).padStart(3, "0")}-p${part.index + 1}`
      const html = previewPageHtml({
        article,
        part,
        content: part.content,
        coverUrl: previewUrlMap.get(article.coverKey),
        totalParts: article.parts.length,
        articleIndex: i,
      })
      fs.writeFileSync(path.join(pagesDir, `${fileBase}.html`), html, "utf8")
      files.push(`pages/${fileBase}.html`)
      totalParts += 1
      totalChars += part.chars
    }
    article.previewFiles = files
    manifestArticles.push({
      index: i + 1,
      key: article.key,
      title: article.title,
      category: article.category,
      collectionPath: article.collectionPath,
      collectionName: article.collectionName,
      digest: article.digest,
      siteUrl: article.siteUrl,
      coverKey: article.coverKey,
      coverInfo: article.coverInfo,
      warnings: article.warnings,
      parts: article.parts.map((part) => ({
        index: part.index + 1,
        title: part.title,
        chars: part.chars,
        bytes: part.bytes,
        mode: part.mode || "full",
        omittedBlocks: part.omittedBlocks || 0,
        previewFile: files[part.index],
      })),
    })
    indexItems.push({
      index: i + 1,
      article,
      files,
    })
  }

  const collections = buildCollections(articles).map((collection) => ({
    path: collection.path,
    name: collection.name,
    count: collection.count,
    articles: collection.articles.map((article) => ({
      key: article.key,
      title: article.title,
      relPath: article.relPath,
      collectionPath: article.collectionPath,
      collectionName: article.collectionName,
      coverKey: article.coverKey,
      coverInfo: article.coverInfo,
      previewFile: article.previewFiles?.[0] || "",
      partCount: article.parts.length,
    })),
  }))

  const warnings = articles.flatMap((article) =>
    article.warnings.map((warning) => `${article.relPath}：${warning}`),
  )
  const manifest = {
    generatedAt: new Date().toISOString(),
    stats: {
      articles: articles.length,
      totalParts,
      totalChars,
      media: [...previewUrlMap.keys()].length,
      warnings: warnings.length,
    },
    warnings,
    collections,
    articles: manifestArticles,
  }
  fs.writeFileSync(path.join(outDir, "manifest.json"), JSON.stringify(manifest, null, 2), "utf8")

  const rows = indexItems
    .map(({ index, article, files }) => {
      const warn = article.warnings.length > 0 ? ` <span class="warn">⚠ ${article.warnings.length}</span>` : ""
      const links = files
        .map((file, partIndex) => `<a href="${file}">第 ${partIndex + 1} 篇</a>`)
        .join(" · ")
      return `<tr>
        <td>${String(index).padStart(3, "0")}</td>
        <td><a class="title" href="${files[0]}">${escapeHtml(article.title)}</a><div class="path">${escapeHtml(article.relPath)}</div></td>
        <td>${escapeHtml(article.collectionPath)}</td>
        <td>${article.parts.length}</td>
        <td>${article.parts.map((p) => p.chars).join(" / ")}</td>
        <td>${links}${warn}</td>
      </tr>`
    })
    .join("\n")

  const indexHtml = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>公众号草稿离线预览</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #f6f1e7; color: #3c352b; font-family: ${BODY_FONT}; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 32px 22px 60px; }
  h1 { font-size: 28px; margin: 0 0 8px; color: #241f18; }
  .lede { color: #7f2b2b; font-size: 14px; margin-bottom: 20px; }
  .stats { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 22px; }
  .stat { border: 1px solid #e2d9c6; background: #fffdf8; padding: 10px 14px; border-radius: 3px; font-size: 13px; }
  .stat strong { color: #7f2b2b; font-size: 18px; margin-right: 4px; }
  .warn { color: #9a3b32; }
  table { width: 100%; border-collapse: collapse; background: #fffdf8; border: 1px solid #e2d9c6; font-size: 13px; }
  th { text-align: left; background: #efe7d8; color: #241f18; padding: 10px 9px; border-bottom: 1px solid #d8cdb8; font-family: ${CODE_FONT}; font-size: 12px; }
  td { padding: 10px 9px; border-bottom: 1px solid #eee5d4; vertical-align: top; line-height: 1.65; }
  tr:last-child td { border-bottom: none; }
  a { color: #7f2b2b; text-decoration: none; border-bottom: 1px solid rgba(127,43,43,0.3); }
  .title { font-weight: 600; font-size: 14px; border-bottom: none; }
  .path { color: #a69b87; font-size: 11px; margin-top: 3px; word-break: break-all; }
  .note { margin-top: 18px; color: #8d806b; font-size: 12px; line-height: 1.8; }
  @media (max-width: 800px) { table { display: block; overflow-x: auto; } }
</style>
</head>
<body>
<div class="wrap">
  <h1>公众号草稿离线预览</h1>
  <div class="lede">CodeCat's 科研笔记 · 纸质学术风排版 · 共 ${manifest.stats.articles} 篇 / ${manifest.stats.totalParts} 个草稿部分</div>
  <div class="stats">
    <div class="stat"><strong>${manifest.stats.articles}</strong>文章</div>
    <div class="stat"><strong>${manifest.stats.totalParts}</strong>草稿部分</div>
    <div class="stat"><strong>${manifest.stats.totalChars.toLocaleString()}</strong>正文字符</div>
    <div class="stat"><strong>${manifest.stats.media}</strong>图片/公式素材</div>
    <div class="stat"><strong>${manifest.stats.warnings}</strong>警告</div>
  </div>
  <p style="margin:0 0 18px;font-size:13px;"><a href="collections.html">按目录合集查看 →</a>（共 ${collections.length} 个合集）</p>
  <table>
    <thead><tr><th>#</th><th>文章</th><th>合集目录</th><th>部分</th><th>字符/部分</th><th>预览</th></tr></thead>
    <tbody>
      ${rows}
    </tbody>
  </table>
  <div class="note">说明：预览页顶部虚线框展示公众号标题、摘要、原文链接、封面图和字数；下方白色卡片模拟公众号正文样式。图片与公式已转换为公众号可上传的本地素材，正式发布时会自动上传并替换为微信图片 URL。</div>
</div>
</body>
</html>`
  fs.writeFileSync(path.join(outDir, "index.html"), indexHtml, "utf8")

  const collectionCards = collections
    .map((collection) => {
      const items = collection.articles
        .map((article) => {
          const cover =
            article.coverInfo?.source === "body-image"
              ? `<span class="cover-tag">正文图封面</span>`
              : `<span class="cover-tag generated">标题卡封面</span>`
          return `<li>
            <a href="${escapeHtml(article.previewFile)}">${escapeHtml(article.title)}</a>
            ${cover}
            <div class="path">${escapeHtml(article.relPath)}</div>
          </li>`
        })
        .join("\n")
      return `<section class="collection" id="collection-${encodeURIComponent(collection.path)}">
        <h2>${escapeHtml(collection.name)} <span class="count">${collection.count} 篇</span></h2>
        <div class="path">目录：${escapeHtml(collection.path)}</div>
        <ul>${items}</ul>
      </section>`
    })
    .join("\n")
  const collectionsHtml = `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>公众号合集整理</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #f6f1e7; color: #3c352b; font-family: ${BODY_FONT}; }
  .wrap { max-width: 980px; margin: 0 auto; padding: 32px 22px 60px; }
  h1 { font-size: 28px; margin: 0 0 8px; color: #241f18; }
  .lede { color: #7f2b2b; font-size: 14px; margin-bottom: 18px; }
  .toc { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 24px; }
  .toc a { font-size: 12px; border: 1px solid #e2d9c6; background: #fffdf8; padding: 4px 9px; border-radius: 3px; }
  .collection { background: #fffdf8; border: 1px solid #e2d9c6; border-radius: 4px; padding: 16px 20px; margin-bottom: 16px; }
  .collection h2 { margin: 0 0 4px; font-size: 19px; color: #241f18; }
  .count { color: #7f2b2b; font-size: 13px; font-weight: 400; }
  .path { color: #a69b87; font-size: 11px; margin: 3px 0 10px; word-break: break-all; }
  ul { margin: 0; padding-left: 20px; }
  li { margin: 7px 0; line-height: 1.6; font-size: 14px; }
  a { color: #7f2b2b; text-decoration: none; border-bottom: 1px solid rgba(127,43,43,0.3); }
  .cover-tag { display: inline-block; margin-left: 6px; padding: 1px 6px; border: 1px solid #d8cdb8; border-radius: 2px; font-size: 10px; color: #5f735f; background: #f4f8f1; vertical-align: 1px; }
  .cover-tag.generated { color: #8d806b; background: #f6f1e7; }
  .note { margin-top: 18px; color: #8d806b; font-size: 12px; line-height: 1.8; }
</style>
</head>
<body>
<div class="wrap">
  <h1>公众号合集整理</h1>
  <div class="lede">按 Papers 目录架构分为 ${collections.length} 个合集 · 共 ${articles.length} 篇文章 · <a href="index.html">返回全部预览</a></div>
  <div class="toc">${collections.map((c) => `<a href="#collection-${encodeURIComponent(c.path)}">${escapeHtml(c.name)}（${c.count}）</a>`).join("")}</div>
  ${collectionCards}
  <div class="note">说明：微信公众号接口暂不支持自动创建/管理合集，请在公众号后台「内容管理 → 合集」中按本页分组创建合集，并按标题将草稿加入对应合集。本清单同时保存在 .wechat-cache/collections.json。</div>
</div>
</body>
</html>`
  fs.writeFileSync(path.join(outDir, "collections.html"), collectionsHtml, "utf8")
  return manifest
}
