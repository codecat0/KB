import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
const siteDir = path.resolve(scriptDir, "..")
const vaultDir = path.resolve(siteDir, "..")
const papersDir = path.join(vaultDir, "Papers")
const picDir = path.join(vaultDir, "Pic")
const contentDir = path.join(siteDir, "content")

const IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp"])
const SKIP_DIRS = new Set([".obsidian", ".git", "node_modules"])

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

function toPosix(p) {
  return p.split(path.sep).join("/")
}

function main() {
  if (!fs.existsSync(papersDir)) {
    throw new Error(`Papers directory not found: ${papersDir}`)
  }

  fs.rmSync(contentDir, { recursive: true, force: true })
  fs.mkdirSync(contentDir, { recursive: true })

  const markdownFiles = walk(papersDir).filter((f) => f.toLowerCase().endsWith(".md"))
  const imageFiles = [...walk(papersDir), ...walk(picDir)].filter((f) =>
    IMAGE_EXTS.has(path.extname(f).toLowerCase()),
  )

  const imagesByBasename = new Map()
  for (const file of imageFiles) {
    const key = path.basename(file)
    if (!imagesByBasename.has(key)) imagesByBasename.set(key, file)
  }

  const copiedAssets = new Set()
  let rewrittenEmbeds = 0
  const missingAssets = new Set()

  const copyAsset = (src) => {
    const rel = toPosix(path.relative(vaultDir, src))
    const dest = path.join(contentDir, rel)
    if (!copiedAssets.has(rel)) {
      fs.mkdirSync(path.dirname(dest), { recursive: true })
      fs.copyFileSync(src, dest)
      copiedAssets.add(rel)
    }
    return rel
  }

  const resolveAsset = (target) => {
    const normalized = target.replace(/\\/g, "/").replace(/^\.\//, "").trim()
    if (!normalized) return null
    const candidates = [
      path.join(vaultDir, normalized),
      path.join(papersDir, normalized),
    ]
    for (const candidate of candidates) {
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate
    }
    const lower = normalized.toLowerCase()
    if (lower.startsWith("pic/")) {
      const candidate = path.join(picDir, normalized.slice(4))
      if (fs.existsSync(candidate)) return candidate
    }
    return imagesByBasename.get(path.basename(normalized)) ?? null
  }

  const embedRegex = /!\[\[([^\]|#]+)((?:\|[^\]]*)?)\]\]/g

  for (const mdFile of markdownFiles) {
    const relMd = toPosix(path.relative(papersDir, mdFile))
    const source = fs.readFileSync(mdFile, "utf8")
    const rewritten = source.replace(embedRegex, (whole, rawTarget, alias) => {
      const target = rawTarget.trim()
      if (!IMAGE_EXTS.has(path.extname(target).toLowerCase())) return whole
      const src = resolveAsset(target)
      if (!src) {
        missingAssets.add(target)
        return whole
      }
      const rel = copyAsset(src)
      rewrittenEmbeds += 1
      return `![[${rel}${alias ?? ""}]]`
    })
    const dest = path.join(contentDir, "Papers", relMd)
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    fs.writeFileSync(dest, rewritten, "utf8")
  }

  const aboutSource = path.join(siteDir, "about.md")
  if (fs.existsSync(aboutSource)) {
    fs.copyFileSync(aboutSource, path.join(contentDir, "about.md"))
  }

  fs.writeFileSync(
    path.join(contentDir, "index.md"),
    [
      "---",
      "title: \"CodeCat's 科研笔记\"",
      "description: 医学影像论文精读、方法梳理与概念沉淀",
      "---",
      "",
    ].join("\n"),
    "utf8",
  )

  console.log(`Prepared ${markdownFiles.length} markdown notes in ${contentDir}`)
  console.log(`Copied ${copiedAssets.size} local images, rewrote ${rewrittenEmbeds} embeds`)
  if (missingAssets.size > 0) {
    console.warn(`Missing local images (${missingAssets.size}):`)
    for (const missing of [...missingAssets].sort()) console.warn(`  - ${missing}`)
  }
}

main()
