import SiteImage from "@/components/site-image";
import PhotosGallery from "@/components/photos-gallery";

export default function PhotosPage() {
  return (
    <>
<section className="page view view-inner on" id="page-photos" aria-label="Photos">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>03 / Photos</b></span><span className="mono">@fsmutimeer</span><span className="mono">Dec 2018 — Sep 2026</span></div>
    <span className="hero-ghost" aria-hidden="true">03</span><h1 className="poster" aria-label="Photos">Pho<span className="poster-chip" aria-hidden="true"><SiteImage asset="ig-gabin-jaba.jpg" alt="" priority /></span><span className="serif">tos</span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">All 93 frames from my Instagram, newest first — from the Kalash valleys to the city. Tap a photo to see it <span className="serif">larger</span> — the <b>▶ Videos</b> filter below plays the video clips right here.</p>
      <div className="hero-side">
        <a href="https://www.instagram.com/_u/fsmutimeer" target="_blank" rel="noopener">@fsmutimeer on Instagram ↗</a>
        <span className="mono">Year rails stick while you scroll</span>
      </div>
    </div>
    <div className="stats">
      <div className="stat"><b>93</b><span className="mono">Frames</span></div>
      <div className="stat"><b>09</b><span className="mono">Years — 2018 to 2026</span></div>
      <div className="stat"><b>42</b><span className="mono">Frames in 2021 alone</span></div>
      <div className="stat"><b>2014<i>→</i></b><span className="mono">Behind a camera since</span></div>
    </div>
  </div>
  <PhotosGallery />
</section>
    </>
  );
}
