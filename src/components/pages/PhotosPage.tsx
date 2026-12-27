import SiteImage from "@/components/site-image";
import PhotosGallery from "@/components/photos-gallery";

export default function PhotosPage() {
  return (
    <>
<section className="page view view-inner on" id="page-photos" aria-label="Photos">
  <div className="hero">
    <div className="hero-meta"><span className="mono">Feroz Shah — <b>03 / Photos</b></span><span className="mono">@fsmutimeer</span></div>
    <span className="hero-ghost" aria-hidden="true">03</span><h1 className="poster" aria-label="Photos">Pho<span className="poster-chip" aria-hidden="true"><SiteImage asset="ig-gabin-jaba.jpg" alt="" priority /></span><span className="serif">tos</span><span className="dot">.</span></h1>
    <div className="hero-row">
      <p className="hero-intro">Tap a photo to see it <span className="serif">larger</span> — the <b>▶ Videos</b> filter below plays the video clips right here.</p>
      <div className="hero-side">
        <a href="https://www.instagram.com/fsmutimeer/" target="_blank" rel="noopener">@fsmutimeer on Instagram ↗</a>
        <span className="mono">Year rails stick while you scroll</span>
      </div>
    </div>
  </div>
  <PhotosGallery />
</section>
    </>
  );
}
