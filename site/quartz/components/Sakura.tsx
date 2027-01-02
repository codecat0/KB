import { QuartzComponent, QuartzComponentConstructor } from "./types"
// @ts-ignore
import script from "./scripts/sakura.inline"

const Sakura: QuartzComponent = () => null

Sakura.afterDOMLoaded = script

export default (() => Sakura) satisfies QuartzComponentConstructor
