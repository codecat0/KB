#!/usr/bin/env node
import crypto from "node:crypto"
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import {
  buildArticles,
  buildCollections,
  materializeArticles,
  writePreview,
  DEFAULT_SITE_BASE,
} from "./wechat-format.mjs"

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
const siteDir = path.resolve(scriptDir, "..")
const cacheDir = path.join(siteDir, ".wechat-cache")
const previewDir = path.join(siteDir, ".wechat-preview")
const statePath = path.join(siteDir, ".wechat-state.json")
const defaultEnvPath = path.join(siteDir, ".wechat.env")
const API_BASE = "https://api.weixin.qq.com"
const UPLOAD_DELAY_MS = 120
const WRITE_DELAY_MS = 380
const UPLOAD_CONCURRENCY = 5

class WxApiError extends Error {
  constructor(errcode, errmsg, context, hint = "") {
    super(`${context}失败：errcode=${errcode} ${errmsg}${hint ? `\n${hint}` : ""}`)
    this.name = "WxApiError"
    this.errcode = errcode
    this.errmsg = errmsg
    this.context = context
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

async function runPool(items, concurrency, worker) {
  let nextIndex = 0
  let completed = 0
  const runners = Array.from({ length: Math.min(Math.max(1, concurrency), items.length) }, async () => {
    while (true) {
      const index = nextIndex
      nextIndex += 1
      if (index >= items.length) return
      await worker(items[index], index)
      completed += 1
      if (completed % 50 === 0 || completed === items.length) {
        console.log(`  ${worker.label || "素材"} ${completed}/${items.length}`)
      }
    }
  })
  await Promise.all(runners)
}

function sha256(data) {
  return crypto.createHash("sha256").update(data).digest("hex")
}

function parseArgs(argv) {
  const opts = {
    mode: "build",
    match: "",
    includeMocs: false,
    limit: 0,
    force: false,
    env: defaultEnvPath,
  }
  const args = [...argv]
  while (args.length > 0) {
    const arg = args.shift()
    if (arg === "build" || arg === "publish") opts.mode = arg
    else if (arg === "--match") opts.match = args.shift() || ""
    else if (arg === "--include-mocs") opts.includeMocs = true
    else if (arg === "--limit") opts.limit = Number(args.shift() || 0)
    else if (arg === "--force") opts.force = true
    else if (arg === "--env") opts.env = path.resolve(process.cwd(), args.shift() || "")
    else if (arg === "--help" || arg === "-h") opts.help = true
    else throw new Error(`未知参数：${arg}`)
  }
  return opts
}

function usage() {
  return `公众号草稿发布工具

用法：
  node scripts/wechat-publish.mjs build [选项]
  node scripts/wechat-publish.mjs publish [选项]

模式：
  build    离线转换全部笔记，生成本地预览及 manifest（不调用微信 API）
  publish  转换并上传图片/公式/封面，创建或更新公众号草稿箱草稿

选项：
  --match <文本>    仅处理路径、标题或文件名包含该文本的笔记
  --limit <数量>    仅处理前 N 篇笔记（按路径排序）
  --include-mocs    同时包含自动生成的目录页（默认跳过 12 篇 MOC）
  --force           publish 时即使内容未变化也更新草稿
  --env <路径>      指定凭据 env 文件（默认 site/.wechat.env）
  --help            显示帮助

凭据配置（site/.wechat.env 或环境变量，二选一，勿提交到仓库）：
  WECHAT_APPID=wx...
  WECHAT_APPSECRET=...
  WECHAT_AUTHOR=CodeCat
  WECHAT_SITE_BASE=${DEFAULT_SITE_BASE}

说明：
  需要微信开发者平台「我的业务 → 公众号/服务号 → 基础信息 → 开发密钥」获取 AppID/AppSecret，
  并把本机公网 IP 加入 API IP 白名单。publish 只写入草稿箱，不会自动群发。`
}

function loadEnvFile(filePath) {
  if (!fs.existsSync(filePath)) return {}
  const result = {}
  for (const line of fs.readFileSync(filePath, "utf8").split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith("#")) continue
    const idx = trimmed.indexOf("=")
    if (idx <= 0) continue
    const key = trimmed.slice(0, idx).trim()
    let value = trimmed.slice(idx + 1).trim()
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1)
    }
    result[key] = value
  }
  return result
}

function loadConfig(envPath) {
  const fileEnv = loadEnvFile(envPath)
  const get = (key, fallback = "") => {
    if (process.env[key] !== undefined && process.env[key] !== "") return process.env[key]
    if (fileEnv[key] !== undefined && fileEnv[key] !== "") return fileEnv[key]
    return fallback
  }
  return {
    appid: get("WECHAT_APPID"),
    appsecret: get("WECHAT_APPSECRET"),
    author: get("WECHAT_AUTHOR", "CodeCat"),
    siteBase: get("WECHAT_SITE_BASE", DEFAULT_SITE_BASE),
  }
}

class UploadCache {
  constructor(filePath) {
    this.filePath = filePath
    if (fs.existsSync(filePath)) {
      try {
        const raw = JSON.parse(fs.readFileSync(filePath, "utf8"))
        this.images = raw.images || {}
        this.covers = raw.covers || {}
      } catch {
        this.images = {}
        this.covers = {}
      }
    } else {
      this.images = {}
      this.covers = {}
    }
  }

  save() {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true })
    fs.writeFileSync(
      this.filePath,
      JSON.stringify({ version: 1, updatedAt: new Date().toISOString(), images: this.images, covers: this.covers }, null, 2),
      "utf8",
    )
  }

  getImage(key) {
    return this.images[key]?.url || ""
  }

  setImage(key, url, meta = {}) {
    this.images[key] = { url, ...meta, uploadedAt: new Date().toISOString() }
    this.save()
  }

  getCover(key) {
    return this.covers[key]?.media_id || ""
  }

  setCover(key, mediaId, meta = {}) {
    this.covers[key] = { media_id: mediaId, ...meta, uploadedAt: new Date().toISOString() }
    this.save()
  }
}

function errorHint(errcode) {
  const hints = {
    40001: "access_token 无效或已过期，已尝试刷新；请确认 AppSecret 正确。",
    40013: "AppID 无效，请检查 WECHAT_APPID。",
    40125: "AppSecret 无效，请检查 WECHAT_APPSECRET。",
    40164: "调用 IP 不在公众号 IP 白名单中。请到微信开发者平台「我的业务 → 公众号/服务号 → 基础信息 → 开发密钥 → API IP白名单」添加本机当前公网 IP 后重试。",
    45009: "接口每日调用额度已用完，请明天再试或到公众号后台重置额度。",
    48001: "公众号没有该接口权限（或账号类型不支持）。",
    40007: "media_id 无效（可能对应草稿或封面已被删除）。",
    40005: "上传图片格式不支持，仅支持 jpg/png。",
    40009: "上传图片尺寸或文件过大（单张需小于 1MB）。",
    41039: "content_source_url 不合法。",
    45166: "正文内容不合法（常见原因：超过 2 万字符、超过 1MB 或含被过滤内容）。",
  }
  return hints[errcode] || ""
}

async function parseWxResponse(res, context) {
  const text = await res.text()
  let data
  try {
    data = JSON.parse(text)
  } catch {
    throw new Error(`${context}失败：HTTP ${res.status}，返回非 JSON 内容`)
  }
  if (!res.ok) {
    throw new Error(`${context}失败：HTTP ${res.status} ${data?.errmsg || ""}`.trim())
  }
  if (data.errcode && data.errcode !== 0) {
    throw new WxApiError(data.errcode, data.errmsg || "", context, errorHint(data.errcode))
  }
  return data
}

async function fetchWithRetry(url, optionsFactory, context, { retries = 2, timeoutMs = 60000 } = {}) {
  let lastError
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetch(url, { ...optionsFactory(), signal: AbortSignal.timeout(timeoutMs) })
      if (res.status >= 500 && attempt < retries) {
        await sleep(700 * (attempt + 1))
        continue
      }
      return await parseWxResponse(res, context)
    } catch (error) {
      if (error instanceof WxApiError) throw error
      lastError = error
      if (attempt < retries) await sleep(700 * (attempt + 1))
      else break
    }
  }
  throw new Error(`${context}失败：${lastError?.message || "网络错误"}`)
}

class WxClient {
  constructor({ appid, appsecret }) {
    this.appid = appid
    this.appsecret = appsecret
    this.token = ""
    this.tokenExpiresAt = 0
  }

  async getToken(force = false) {
    if (!force && this.token && Date.now() < this.tokenExpiresAt) return this.token
    const query = new URLSearchParams({
      grant_type: "client_credential",
      appid: this.appid,
      secret: this.appsecret,
    })
    const url = `${API_BASE}/cgi-bin/token?${query.toString()}`
    const data = await fetchWithRetry(
      url,
      () => ({ method: "GET" }),
      "获取 access_token",
      { retries: 2, timeoutMs: 30000 },
    )
    if (!data.access_token) throw new Error("获取 access_token 失败：响应中缺少 access_token")
    this.token = data.access_token
    this.tokenExpiresAt = Date.now() + Math.max(60, Number(data.expires_in || 7200) - 300) * 1000
    return this.token
  }

  invalidateToken() {
    this.token = ""
    this.tokenExpiresAt = 0
  }

  async callWithToken(apiPath, optionsFactory, context, opts = {}) {
    let refreshed = false
    while (true) {
      const token = await this.getToken()
      const sep = apiPath.includes("?") ? "&" : "?"
      const url = `${API_BASE}${apiPath}${sep}access_token=${encodeURIComponent(token)}`
      try {
        return await fetchWithRetry(url, optionsFactory, context, opts)
      } catch (error) {
        const tokenExpired =
          error instanceof WxApiError &&
          (error.errcode === 40001 || error.errcode === 42001)
        const credentialError =
          error instanceof WxApiError && /invalid credential|access_token/i.test(error.errmsg || "")
        if ((tokenExpired || credentialError) && !refreshed) {
          refreshed = true
          this.invalidateToken()
          await this.getToken(true)
          continue
        }
        throw error
      }
    }
  }

  async uploadArticleImage(item) {
    const buffer = fs.readFileSync(item.filePath)
    const buildForm = () => {
      const form = new FormData()
      form.append("media", new Blob([buffer], { type: item.mime }), `${item.key.slice(0, 12)}.${item.ext}`)
      return { method: "POST", body: form }
    }
    const data = await this.callWithToken(
      "/cgi-bin/media/uploadimg",
      buildForm,
      `上传正文图片 ${item.key.slice(0, 12)}.${item.ext}`,
      { retries: 2, timeoutMs: 60000 },
    )
    if (!data.url) throw new Error(`上传正文图片失败：响应中缺少 url（${item.key.slice(0, 12)}）`)
    return data.url
  }

  async addCoverMaterial(item, title) {
    const buffer = fs.readFileSync(item.filePath)
    const buildForm = () => {
      const form = new FormData()
      form.append("media", new Blob([buffer], { type: item.mime }), `cover-${item.key.slice(0, 12)}.${item.ext}`)
      form.append("description", JSON.stringify({ title: title.slice(0, 60) }))
      return { method: "POST", body: form }
    }
    const data = await this.callWithToken(
      "/cgi-bin/material/add_material?type=image",
      buildForm,
      `上传封面素材 ${item.key.slice(0, 12)}.${item.ext}`,
      { retries: 2, timeoutMs: 60000 },
    )
    if (!data.media_id) throw new Error(`上传封面素材失败：响应中缺少 media_id（${item.key.slice(0, 12)}）`)
    return data.media_id
  }

  async addDraft(articlePayload) {
    const body = JSON.stringify({ articles: [articlePayload] })
    const data = await this.callWithToken(
      "/cgi-bin/draft/add",
      () => ({ method: "POST", headers: { "content-type": "application/json" }, body }),
      `创建草稿「${articlePayload.title}」`,
      { retries: 0, timeoutMs: 60000 },
    )
    if (!data.media_id) throw new Error(`创建草稿失败：响应中缺少 media_id（${articlePayload.title}）`)
    return data.media_id
  }

  async updateDraft(mediaId, articlePayload) {
    const body = JSON.stringify({ media_id: mediaId, index: 0, articles: articlePayload })
    await this.callWithToken(
      "/cgi-bin/draft/update",
      () => ({ method: "POST", headers: { "content-type": "application/json" }, body }),
      `更新草稿「${articlePayload.title}」`,
      { retries: 0, timeoutMs: 60000 },
    )
  }

  async deleteDraft(mediaId, title = "") {
    const body = JSON.stringify({ media_id: mediaId })
    await this.callWithToken(
      "/cgi-bin/draft/delete",
      () => ({ method: "POST", headers: { "content-type": "application/json" }, body }),
      `删除旧拆分草稿「${title || mediaId}」`,
      { retries: 0, timeoutMs: 60000 },
    )
  }
}

function loadState() {
  if (!fs.existsSync(statePath)) return { version: 1, articles: {} }
  try {
    const raw = JSON.parse(fs.readFileSync(statePath, "utf8"))
    return { version: 1, articles: raw.articles || {} }
  } catch {
    return { version: 1, articles: {} }
  }
}

function saveState(state) {
  fs.writeFileSync(statePath, JSON.stringify({ ...state, updatedAt: new Date().toISOString() }, null, 2), "utf8")
}

function draftSignature(payload, coverId) {
  return sha256(
    JSON.stringify({
      title: payload.title,
      author: payload.author,
      digest: payload.digest,
      content: payload.content,
      content_source_url: payload.content_source_url,
      thumb_media_id: coverId,
      need_open_comment: payload.need_open_comment,
      only_fans_can_comment: payload.only_fans_can_comment,
    }),
  )
}

async function runBuild(opts, config) {
  const result = await buildArticles({
    includeMocs: opts.includeMocs,
    match: opts.match,
    limit: opts.limit,
    siteBase: config.siteBase,
    cacheDir,
  })
  const manifest = await writePreview({
    articles: result.articles,
    mediaStore: result.mediaStore,
    usedMedia: result.usedMedia,
    outDir: previewDir,
    cacheDir,
  })
  const stats = manifest.stats
  console.log(
    `转换完成：${stats.articles} 篇文章 / ${stats.totalParts} 个草稿部分 / ${stats.media} 个图片与公式素材 / ${stats.warnings} 条警告`,
  )
  console.log(`预览入口：${path.join(previewDir, "index.html")}`)
  console.log(`清单文件：${path.join(previewDir, "manifest.json")}`)
  if (manifest.warnings.length > 0) {
    console.log("警告：")
    for (const warning of manifest.warnings.slice(0, 30)) console.log(`  - ${warning}`)
    if (manifest.warnings.length > 30) console.log(`  ... 其余 ${manifest.warnings.length - 30} 条见 manifest.json`)
  }
  return manifest
}

async function runPublish(opts, config) {
  if (!config.appid || !config.appsecret) {
    throw new Error(
      "缺少公众号凭据。请先在 site/.wechat.env 中填写 WECHAT_APPID 和 WECHAT_APPSECRET（可参考 site/.wechat.env.example），或通过环境变量传入。",
    )
  }

  const result = await buildArticles({
    includeMocs: opts.includeMocs,
    match: opts.match,
    limit: opts.limit,
    siteBase: config.siteBase,
    cacheDir,
  })
  if (result.articles.length === 0) throw new Error("没有匹配到可发布的文章")

  const manifest = await writePreview({
    articles: result.articles,
    mediaStore: result.mediaStore,
    usedMedia: result.usedMedia,
    outDir: previewDir,
    cacheDir,
  })
  console.log(`离线转换完成：${manifest.stats.articles} 篇文章 / ${manifest.stats.totalParts} 个部分，共 ${manifest.collections.length} 个合集，开始上传素材…`)

  const client = new WxClient(config)
  const uploadCache = new UploadCache(path.join(cacheDir, "uploads.json"))
  await client.getToken(true)

  const descriptors = result.mediaStore.descriptors()
  const articleMedia = descriptors.filter((item) => item.kind !== "cover")
  const covers = descriptors.filter((item) => item.kind === "cover")
  const urlMap = new Map()
  const coverIds = new Map()

  let uploadedImages = 0
  let cachedImages = 0
  const uploadImageWorker = async (item) => {
    const cached = uploadCache.getImage(item.key)
    if (cached) {
      urlMap.set(item.key, cached)
      cachedImages += 1
      return
    }
    const url = await client.uploadArticleImage(item)
    uploadCache.setImage(item.key, url, { kind: item.kind, ext: item.ext })
    urlMap.set(item.key, url)
    uploadedImages += 1
    await sleep(UPLOAD_DELAY_MS)
  }
  uploadImageWorker.label = "正文素材"
  await runPool(articleMedia, UPLOAD_CONCURRENCY, uploadImageWorker)
  if (articleMedia.length > 0) {
    console.log(`  正文素材完成（新上传 ${uploadedImages}，缓存命中 ${cachedImages}）`)
  }

  let uploadedCovers = 0
  let cachedCovers = 0
  const uploadCoverWorker = async (item) => {
    const cached = uploadCache.getCover(item.key)
    if (cached) {
      coverIds.set(item.key, cached)
      cachedCovers += 1
      return
    }
    const mediaId = await client.addCoverMaterial(item, `cover-${item.key.slice(0, 12)}`)
    uploadCache.setCover(item.key, mediaId, { kind: "cover" })
    coverIds.set(item.key, mediaId)
    uploadedCovers += 1
    await sleep(UPLOAD_DELAY_MS)
  }
  uploadCoverWorker.label = "封面素材"
  await runPool(covers, UPLOAD_CONCURRENCY, uploadCoverWorker)
  if (covers.length > 0) {
    console.log(`  封面素材完成（新上传 ${uploadedCovers}，缓存命中 ${cachedCovers}）`)
  }

  await materializeArticles(result.articles, result.mediaStore, async (item) => {
    if (item.kind === "cover") return null
    return urlMap.get(item.key) || null
  })

  const state = loadState()
  let created = 0
  let updated = 0
  let skipped = 0
  let removed = 0
  let decommissioned = 0
  const failed = []
  const author = String(config.author || "CodeCat").slice(0, 16)

  for (let articleIdx = 0; articleIdx < result.articles.length; articleIdx += 1) {
    const article = result.articles[articleIdx]
    const coverId = coverIds.get(article.coverKey)
    if (!coverId) throw new Error(`缺少封面素材映射：${article.relPath}`)
    const prevEntry = state.articles[article.key] || { parts: [] }
    const prevParts = Array.isArray(prevEntry.parts) ? prevEntry.parts : []
    const newStateParts = []
    const staleDrafts = Array.isArray(prevEntry.staleDrafts) ? [...prevEntry.staleDrafts] : []

    for (const part of article.parts) {
      const payload = {
        article_type: "news",
        title: part.title,
        author,
        digest: article.digest,
        content: part.content,
        content_source_url: article.siteUrl,
        thumb_media_id: coverId,
        need_open_comment: 0,
        only_fans_can_comment: 0,
      }
      const signature = draftSignature(payload, coverId)
      const prev = prevParts[part.index]
      if (prev && prev.mediaId && prev.signature === signature && !opts.force) {
        newStateParts.push(prev)
        skipped += 1
        continue
      }
      try {
        if (prev && prev.mediaId) {
          try {
            await client.updateDraft(prev.mediaId, payload)
            newStateParts.push({
              mediaId: prev.mediaId,
              title: part.title,
              signature,
              chars: part.chars,
              bytes: part.bytes,
              updatedAt: new Date().toISOString(),
            })
            updated += 1
          } catch (error) {
            if (error instanceof WxApiError && error.errcode === 40007) {
              const mediaId = await client.addDraft(payload)
              newStateParts.push({
                mediaId,
                title: part.title,
                signature,
                chars: part.chars,
                bytes: part.bytes,
                updatedAt: new Date().toISOString(),
              })
              created += 1
            } else {
              throw error
            }
          }
        } else {
          const mediaId = await client.addDraft(payload)
          newStateParts.push({
            mediaId,
            title: part.title,
            signature,
            chars: part.chars,
            bytes: part.bytes,
            updatedAt: new Date().toISOString(),
          })
          created += 1
        }
        state.articles[article.key] = {
          parts: [...newStateParts, ...prevParts.slice(part.index + 1)],
          staleDrafts,
          title: article.title,
          collectionPath: article.collectionPath,
          collectionName: article.collectionName,
          updatedAt: new Date().toISOString(),
        }
        saveState(state)
        await sleep(WRITE_DELAY_MS)
      } catch (error) {
        failed.push({ relPath: article.relPath, part: part.index + 1, title: part.title, error: error.message })
        throw error
      }
    }

    for (const extra of prevParts.slice(article.parts.length)) {
      if (!extra || !extra.mediaId) continue
      if (!staleDrafts.some((entry) => entry.mediaId === extra.mediaId)) {
        staleDrafts.push({ mediaId: extra.mediaId, title: extra.title || "", detectedAt: new Date().toISOString() })
      }
    }
    state.articles[article.key] = {
      parts: newStateParts,
      staleDrafts,
      title: article.title,
      collectionPath: article.collectionPath,
      collectionName: article.collectionName,
      updatedAt: new Date().toISOString(),
    }
    saveState(state)

    if (staleDrafts.length > 0) {
      const deletedIds = new Set()
      for (const stale of staleDrafts) {
        if (!stale?.mediaId) continue
        try {
          await client.deleteDraft(stale.mediaId, stale.title || "")
          deletedIds.add(stale.mediaId)
          removed += 1
          console.log(`  已删除旧拆分草稿：${stale.title || stale.mediaId}`)
        } catch (error) {
          if (error instanceof WxApiError && error.errcode === 40007) {
            deletedIds.add(stale.mediaId)
          } else if (error instanceof WxApiError && error.errcode === 45009) {
            throw error
          } else {
            console.log(`  警告：删除旧草稿 ${stale.mediaId} 失败：${error.message}`)
          }
        }
        await sleep(WRITE_DELAY_MS)
      }
      if (deletedIds.size > 0) {
        const remainingStale = staleDrafts.filter((entry) => !deletedIds.has(entry.mediaId))
        state.articles[article.key] = {
          ...state.articles[article.key],
          staleDrafts: remainingStale,
          updatedAt: new Date().toISOString(),
        }
        saveState(state)
      }
    }
    const modeLabel = article.parts
      .map((part) =>
        part.mode === "condensed"
          ? `单篇精简，省略 ${part.omittedBlocks} 个内容块`
          : part.mode === "compact"
            ? "单篇紧凑"
            : "单篇完整",
      )
      .join(" / ")
    console.log(
      `[${articleIdx + 1}/${result.articles.length}] ${article.title}：${article.parts.length} 篇（${article.parts.map((p) => p.chars).join(" / ")} 字符，${modeLabel}）`,
    )
  }

  const isFullSync = !opts.match && !(opts.limit > 0)
  if (isFullSync) {
    const currentKeys = new Set(result.articles.map((article) => article.key))
    for (const [key, entry] of Object.entries(state.articles)) {
      if (currentKeys.has(key)) continue
      const prevParts = Array.isArray(entry?.parts) ? entry.parts : []
      const prevStale = Array.isArray(entry?.staleDrafts) ? entry.staleDrafts : []
      const remainingParts = []
      const remainingStale = []
      for (const part of prevParts) {
        if (!part?.mediaId) continue
        try {
          await client.deleteDraft(part.mediaId, part.title || entry?.title || "")
          decommissioned += 1
        } catch (error) {
          if (error instanceof WxApiError && error.errcode === 40007) {
            // 已不存在
          } else if (error instanceof WxApiError && error.errcode === 45009) {
            throw error
          } else {
            console.log(`  警告：删除下架草稿 ${part.mediaId} 失败：${error.message}`)
            remainingParts.push(part)
          }
        }
        await sleep(WRITE_DELAY_MS)
      }
      for (const stale of prevStale) {
        if (!stale?.mediaId) continue
        try {
          await client.deleteDraft(stale.mediaId, stale.title || "")
          decommissioned += 1
        } catch (error) {
          if (error instanceof WxApiError && error.errcode === 40007) {
            // 已不存在
          } else if (error instanceof WxApiError && error.errcode === 45009) {
            throw error
          } else {
            remainingStale.push(stale)
          }
        }
        await sleep(WRITE_DELAY_MS)
      }
      if (remainingParts.length === 0 && remainingStale.length === 0) {
        delete state.articles[key]
      } else {
        state.articles[key] = {
          ...entry,
          parts: remainingParts,
          staleDrafts: remainingStale,
          updatedAt: new Date().toISOString(),
        }
      }
      saveState(state)
      console.log(`  已下架不再发布的草稿：${entry?.title || key}`)
    }
  }

  const collections = buildCollections(result.articles).map((collection) => ({
    path: collection.path,
    name: collection.name,
    count: collection.count,
    articles: collection.articles.map((article) => ({
      key: article.key,
      relPath: article.relPath,
      title: article.title,
      collectionPath: article.collectionPath,
      collectionName: article.collectionName,
      coverInfo: article.coverInfo,
      draftMediaIds: (state.articles[article.key]?.parts || [])
        .map((part) => part.mediaId)
        .filter(Boolean),
    })),
  }))
  const collectionsPath = path.join(cacheDir, "collections.json")
  if (isFullSync) {
    fs.writeFileSync(
      collectionsPath,
      JSON.stringify(
        {
          generatedAt: new Date().toISOString(),
          totalArticles: result.articles.length,
          totalCollections: collections.length,
          collections,
        },
        null,
        2,
      ),
      "utf8",
    )
  }

  console.log("")
  const leftoverStale = Object.values(state.articles).reduce(
    (sum, entry) => sum + (Array.isArray(entry.staleDrafts) ? entry.staleDrafts.length : 0),
    0,
  )
  console.log(
    `草稿同步完成：新建 ${created}、更新 ${updated}、跳过未变化 ${skipped}、清理旧拆分草稿 ${removed}、下架移除 ${decommissioned}；素材新上传 ${uploadedImages + uploadedCovers}、缓存命中 ${cachedImages + cachedCovers}`,
  )
  if (leftoverStale > 0) {
    console.log(`警告：仍有 ${leftoverStale} 个旧拆分草稿未清理，重新运行脚本会继续尝试删除。`)
  }
  console.log(`状态文件：${statePath}`)
  console.log(`合集清单：${collectionsPath}`)
  console.log(`合集预览：${path.join(previewDir, "collections.html")}`)
  console.log(`离线预览：${path.join(previewDir, "index.html")}`)
  console.log("草稿已写入公众号后台草稿箱，未自动群发；请到公众号后台检查排版后再决定是否发表。")
  console.log("微信公众号接口不支持自动创建合集，请按「合集清单/合集预览」的分组，在公众号后台「内容管理 → 合集」中创建并加入对应草稿。")
  if (failed.length > 0) console.log(`失败 ${failed.length} 条，详见上方报错。`)
}

async function main() {
  const opts = parseArgs(process.argv.slice(2))
  if (opts.help) {
    console.log(usage())
    return
  }
  const config = loadConfig(opts.env)
  if (opts.mode === "build") {
    await runBuild(opts, config)
  } else if (opts.mode === "publish") {
    await runPublish(opts, config)
  }
}

main().catch((error) => {
  console.error(`错误：${error.message}`)
  if (process.env.WECHAT_DEBUG && error.stack) console.error(error.stack)
  process.exitCode = 1
})
