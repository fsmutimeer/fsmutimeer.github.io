import SiteImage from "@/components/site-image";

export default function SiteTail() {
  return (
    <>
<div id="preview-home" aria-hidden="true"></div>
<div id="preview-inner" aria-hidden="true"><div className="pv-icon"></div><div className="pv-name"></div><div className="pv-meta"></div><div className="pv-foot"><span>Click to open</span><span>↗</span></div></div>

<div id="lightbox" role="dialog" aria-modal="true" aria-label="Photo viewer"><div id="lbProgress"></div>
  <div className="lb-top"><span className="mono" id="lbCount"></span><button className="lb-btn" id="lbClose" type="button" aria-label="Close photo viewer">✕</button></div>
  <div className="lb-stage">
    <button className="lb-btn lb-prev" id="lbPrev" type="button" aria-label="Previous photo">←</button>
    <SiteImage asset="ig-gabin-jaba.jpg" alt="Selected photo" id="lbImg" />
    <button className="lb-btn lb-next" id="lbNext" type="button" aria-label="Next photo">→</button>
  </div>
  <div className="lb-cap"><span><span className="t" id="lbTitle"></span> <span className="mono" id="lbMeta"></span></span><a id="lbLink" href="https://www.instagram.com/fsmutimeer/" target="_blank" rel="noopener">Open on Instagram ↗</a></div>
</div>
    </>
  );
}
