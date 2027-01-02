type StatsRow = {
  views?: unknown
  likes?: unknown
}

const toCount = (value: unknown): number => {
  const n = typeof value === "number" ? value : Number(value)
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 0
}

const localDate = () => {
  const d = new Date()
  const m = String(d.getMonth() + 1).padStart(2, "0")
  const day = String(d.getDate()).padStart(2, "0")
  return `${d.getFullYear()}-${m}-${day}`
}

const storage = {
  get(key: string): string | null {
    try {
      return localStorage.getItem(key)
    } catch {
      return null
    }
  },
  set(key: string, value: string) {
    try {
      localStorage.setItem(key, value)
    } catch {
      // Ignore storage failures (private mode / blocked storage)
    }
  },
}

const rpc = async (
  root: HTMLElement,
  fn: string,
  payload: Record<string, unknown>,
): Promise<StatsRow | undefined> => {
  const base = (root.dataset.supabaseUrl ?? "").replace(/\/+$/, "")
  const key = root.dataset.supabaseAnonKey ?? ""
  if (!base || !key) throw new Error("Supabase config missing")

  const headers: Record<string, string> = {
    apikey: key,
    "Content-Type": "application/json",
  }
  if (key.split(".").length === 3) {
    headers.Authorization = `Bearer ${key}`
  }

  const res = await fetch(`${base}/rest/v1/rpc/${fn}`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(`Supabase RPC ${fn} failed: ${res.status}`)
  const data: unknown = await res.json()
  if (Array.isArray(data)) return data[0] as StatsRow | undefined
  if (data && typeof data === "object") return data as StatsRow
  return undefined
}

document.addEventListener("nav", () => {
  const root = document.querySelector<HTMLElement>(".engagement")
  if (!root) return

  const slug = root.dataset.slug ?? ""
  const button = root.querySelector<HTMLButtonElement>(".engagement-like")
  const viewsEl = root.querySelector<HTMLElement>("[data-views]")
  const likesEl = root.querySelector<HTMLElement>("[data-likes]")
  const heartEl = root.querySelector<HTMLElement>(".engagement-heart")
  if (!slug || !button || !viewsEl || !likesEl || !heartEl) return

  const likedKey = `kb-liked:${slug}`
  let liked = storage.get(likedKey) === "1"
  let views = -1
  let likes = -1
  let busy = false
  let destroyed = false

  const render = () => {
    viewsEl.textContent = views < 0 ? "—" : String(views)
    likesEl.textContent = likes < 0 ? "—" : String(likes)
    button.classList.toggle("is-liked", liked)
    button.setAttribute("aria-pressed", liked ? "true" : "false")
    button.setAttribute("aria-label", liked ? "取消点赞" : "点赞")
    heartEl.textContent = liked ? "♥" : "♡"
  }
  render()

  const load = async () => {
    try {
      const current = await rpc(root, "kb_get_stats", { p_slug: slug })
      if (destroyed) return
      let data = {
        views: toCount(current?.views),
        likes: toCount(current?.likes),
      }

      const viewedKey = `kb-viewed:${slug}:${localDate()}`
      if (storage.get(viewedKey) !== "1") {
        const incremented = await rpc(root, "kb_increment_view", { p_slug: slug })
        if (destroyed) return
        if (incremented) {
          data = {
            views: toCount(incremented.views),
            likes: toCount(incremented.likes),
          }
        }
        storage.set(viewedKey, "1")
      }

      views = data.views
      likes = data.likes
      root.classList.remove("engagement-error")
      render()
    } catch {
      if (destroyed) return
      root.classList.add("engagement-error")
      render()
    }
  }

  const toggle = async () => {
    if (busy) return
    busy = true
    const prevLiked = liked
    const prevLikes = likes
    const delta = liked ? -1 : 1

    liked = !liked
    likes = Math.max(0, (likes < 0 ? 0 : likes) + delta)
    render()

    try {
      const updated = await rpc(root, "kb_set_like", { p_slug: slug, p_delta: delta })
      if (destroyed) return
      if (updated) {
        if (updated.likes !== undefined) likes = toCount(updated.likes)
        if (views < 0 && updated.views !== undefined) views = toCount(updated.views)
      }
      storage.set(likedKey, liked ? "1" : "0")
      render()
    } catch {
      if (destroyed) return
      liked = prevLiked
      likes = prevLikes
      render()
    } finally {
      busy = false
    }
  }

  button.addEventListener("click", toggle)
  window.addCleanup(() => {
    destroyed = true
    button.removeEventListener("click", toggle)
  })

  load()
})
