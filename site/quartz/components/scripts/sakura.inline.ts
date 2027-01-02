type Petal = {
  x: number
  y: number
  vx: number
  vy: number
  size: number
  angle: number
  spin: number
  age: number
  life: number
  hue: number
  lightness: number
  phase: number
  sway: number
}

const reducedMotion = () =>
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches

function initSakura() {
  const win = window as Window & { __kbSakura?: HTMLCanvasElement }
  if (document.body === null || reducedMotion()) return

  const existing = win.__kbSakura
  if (existing) {
    if (!existing.isConnected) {
      document.body.appendChild(existing)
      window.dispatchEvent(new Event("resize"))
    }
    return
  }

  const canvas = document.createElement("canvas")
  canvas.className = "sakura-canvas"
  canvas.setAttribute("aria-hidden", "true")
  Object.assign(canvas.style, {
    position: "fixed",
    inset: "0",
    width: "100%",
    height: "100%",
    pointerEvents: "none",
    zIndex: "9999",
  })
  win.__kbSakura = canvas
  document.body.appendChild(canvas)

  const ctx = canvas.getContext("2d")
  if (!ctx) return

  let dpr = Math.min(window.devicePixelRatio || 1, 2)
  const resize = () => {
    dpr = Math.min(window.devicePixelRatio || 1, 2)
    const width = Math.max(1, Math.floor(window.innerWidth * dpr))
    const height = Math.max(1, Math.floor(window.innerHeight * dpr))
    if (canvas.width === width && canvas.height === height) return
    canvas.width = width
    canvas.height = height
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  }
  resize()
  window.addEventListener("resize", resize)

  const petals: Petal[] = []
  let raf = 0
  let last = 0

  const tick = (now: number) => {
    const dt = Math.min(34, now - last) / 16.667
    last = now
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight)

    for (let i = petals.length - 1; i >= 0; i--) {
      const p = petals[i]
      p.age += dt * 16.667
      if (p.age >= p.life) {
        petals.splice(i, 1)
        continue
      }

      p.vy += 0.045 * dt
      p.vx *= Math.pow(0.985, dt)
      p.x += (p.vx + Math.sin(p.phase + p.age * 0.004) * p.sway * 0.6) * dt
      p.y += p.vy * dt
      p.angle += p.spin * dt

      const t = p.age / p.life
      const alpha = t < 0.7 ? 1 : Math.max(0, 1 - (t - 0.7) / 0.3)
      const s = p.size * (0.75 + 0.25 * Math.min(1, t * 4))

      ctx.save()
      ctx.translate(p.x, p.y)
      ctx.rotate(p.angle)
      ctx.globalAlpha = alpha
      ctx.fillStyle = `hsl(${p.hue} 72% ${p.lightness}%)`
      ctx.beginPath()
      ctx.moveTo(0, -s)
      ctx.bezierCurveTo(s * 0.95, -s * 0.85, s * 0.9, s * 0.45, 0, s)
      ctx.bezierCurveTo(-s * 0.55, s * 0.45, -s * 0.9, -s * 0.25, 0, -s)
      ctx.closePath()
      ctx.fill()
      ctx.restore()
    }

    if (petals.length > 0) {
      raf = requestAnimationFrame(tick)
    } else {
      raf = 0
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight)
    }
  }

  const burst = (x: number, y: number) => {
    resize()
    const count = 10 + Math.floor(Math.random() * 7)
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2
      const speed = 1.2 + Math.random() * 3.6
      petals.push({
        x,
        y,
        vx: Math.cos(angle) * speed + (Math.random() - 0.5) * 1.2,
        vy: Math.sin(angle) * speed - 1.5 - Math.random() * 1.5,
        size: 5 + Math.random() * 6,
        angle: Math.random() * Math.PI * 2,
        spin: (Math.random() - 0.5) * 0.22,
        age: 0,
        life: 900 + Math.random() * 700,
        hue: 340 + Math.random() * 18,
        lightness: 76 + Math.random() * 12,
        phase: Math.random() * Math.PI * 2,
        sway: 0.6 + Math.random() * 1.4,
      })
    }
    if (petals.length > 200) petals.splice(0, petals.length - 200)
    if (!raf) {
      last = performance.now()
      raf = requestAnimationFrame(tick)
    }
  }

  document.addEventListener(
    "pointerdown",
    (e: PointerEvent) => {
      if (e.pointerType === "mouse" && e.button !== 0) return
      burst(e.clientX, e.clientY)
    },
    { passive: true },
  )
}

document.addEventListener("nav", initSakura)
if (document.readyState !== "loading") initSakura()
