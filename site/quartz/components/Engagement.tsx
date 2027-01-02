import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"
// @ts-ignore
import script from "./scripts/engagement.inline"

type Options = {
  supabaseUrl: string
  supabaseAnonKey: string
}

export default ((opts: Options) => {
  const Engagement: QuartzComponent = ({ fileData, displayClass }: QuartzComponentProps) => {
    const slug = fileData.slug
    if (!slug || !opts.supabaseUrl || !opts.supabaseAnonKey) return null

    return (
      <section
        class={classNames(displayClass, "engagement")}
        data-slug={slug}
        data-supabase-url={opts.supabaseUrl}
        data-supabase-anon-key={opts.supabaseAnonKey}
        aria-label="文章互动"
      >
        <div class="engagement-stats">
          <span class="engagement-item engagement-views">
            <span class="engagement-label">阅读</span>
            <strong data-views>—</strong>
          </span>
          <button class="engagement-like" type="button" aria-pressed="false">
            <span class="engagement-heart" aria-hidden="true">
              ♡
            </span>
            <span class="engagement-label">赞</span>
            <strong data-likes>—</strong>
          </button>
        </div>
      </section>
    )
  }

  Engagement.afterDOMLoaded = script

  return Engagement
}) satisfies QuartzComponentConstructor<Options>
