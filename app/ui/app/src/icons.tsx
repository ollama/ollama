import { useSyncExternalStore } from "react";

// Icons are SF Symbols, sized and weighted as Swift's
// Image(systemName:).font(.system(size:weight:)). On
// a Mac the window draws each symbol (window_darwin.m serves
// /symbol/<name>?size=&weight= as an image at three times its size), and
// the page paints it in the text's color through a mask, at the symbol's
// own size. Elsewhere (Windows, and a browser during `npm run dev`) a line
// drawing of the same name stands in.

export type Weight = "regular" | "medium" | "semibold" | "bold";

const symbols = !!window.webkit?.messageHandlers?.ollama;

// The stand-ins, on a 24-point grid, after the system icons.
const drawings: Record<string, string> = {
  "bubble.left":
    '<path d="M20 11.5a7.5 7.5 0 0 1-11.1 6.6L4 19.5l1.3-4.4A7.5 7.5 0 1 1 20 11.5z"/>',
  "square.grid.2x2":
    '<rect x="4" y="4" width="6.6" height="6.6" rx="1.9"/><rect x="13.4" y="4" width="6.6" height="6.6" rx="1.9"/><rect x="4" y="13.4" width="6.6" height="6.6" rx="1.9"/><rect x="13.4" y="13.4" width="6.6" height="6.6" rx="1.9"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  doc: '<path d="M7 3.5h6.5L18 8v12.5H7z"/><path d="M13.5 3.5V8H18"/>',
  "square.and.pencil":
    '<path d="M11 4.5H6.5a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V13"/><path d="M17.5 3.5l3 3-8 8-3.5.5.5-3.5z"/>',
  lightbulb:
    '<path d="M9 17.5h6M10 20.5h4M12 3.5a6 6 0 0 0-3.6 10.8c.7.6 1.1 1.4 1.1 2.2h5c0-.8.4-1.6 1.1-2.2A6 6 0 0 0 12 3.5z"/>',
  "arrow.up": '<path d="M12 19V5.5M6.5 11 12 5.5l5.5 5.5"/>',
  "arrow.down": '<path d="M12 5v13.5M6.5 13l5.5 5.5 5.5-5.5"/>',
  "stop.fill":
    '<rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none"/>',
  xmark: '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
  "chevron.down": '<path d="M7 10l5 5 5-5"/>',
  "chevron.right": '<path d="M10 7l5 5-5 5"/>',
  "chevron.left": '<path d="M14 7l-5 5 5 5"/>',
  checkmark: '<path d="M5.5 12.5l4 4 9-9.5"/>',
  "hand.raised":
    '<path d="M8.5 12.5V6.8a1.4 1.4 0 0 1 2.8 0v4.7M11.3 11V5.4a1.4 1.4 0 0 1 2.8 0V11M14.1 11V6.6a1.4 1.4 0 0 1 2.8 0v5.9M16.9 10a1.4 1.4 0 0 1 2.8 0v4.2a6.8 6.8 0 0 1-6.8 6.8h-1a6.3 6.3 0 0 1-5.3-2.9l-2.4-3.8a1.5 1.5 0 0 1 2.5-1.7l1.8 2.3"/>',
  "hand.raised.slash":
    '<path d="M8.5 12.5V6.8a1.4 1.4 0 0 1 2.8 0v4.7M11.3 11V5.4a1.4 1.4 0 0 1 2.8 0V11M14.1 11V6.6a1.4 1.4 0 0 1 2.8 0v5.9M16.9 10a1.4 1.4 0 0 1 2.8 0v4.2a6.8 6.8 0 0 1-6.8 6.8h-1a6.3 6.3 0 0 1-5.3-2.9l-2.4-3.8a1.5 1.5 0 0 1 2.5-1.7l1.8 2.3M4 4l16 16"/>',
  cpu: '<rect x="6.5" y="6.5" width="11" height="11" rx="2"/><path d="M10 10h4v4h-4zM9.5 3v3.5M14.5 3v3.5M9.5 17.5V21M14.5 17.5V21M3 9.5h3.5M3 14.5h3.5M17.5 9.5H21M17.5 14.5H21"/>',
  cloud:
    '<path d="M7.5 18.5a4.5 4.5 0 0 1-.4-9A5.8 5.8 0 0 1 18.2 9a4.75 4.75 0 0 1-.7 9.5z"/>',
  gearshape:
    '<circle cx="12" cy="12" r="3"/><path d="M19.4 13.5a7.6 7.6 0 0 0 0-3l2-1.6-2-3.4-2.4 1a7.6 7.6 0 0 0-2.6-1.5L14 2.5h-4l-.4 2.5A7.6 7.6 0 0 0 7 6.5l-2.4-1-2 3.4 2 1.6a7.6 7.6 0 0 0 0 3l-2 1.6 2 3.4 2.4-1a7.6 7.6 0 0 0 2.6 1.5l.4 2.5h4l.4-2.5a7.6 7.6 0 0 0 2.6-1.5l2.4 1 2-3.4z"/>',
  folder:
    '<path d="M3.5 7.5a2 2 0 0 1 2-2h3.7l2 2.2h7.3a2 2 0 0 1 2 2v7.8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/>',
  magnifyingglass: '<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.6-4.6"/>',
  globe:
    '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17M12 3.5c-2.8 2.6-2.8 14.4 0 17M12 3.5c2.8 2.6 2.8 14.4 0 17"/>',
  exclamationmark: '<path d="M12 6.5v8M12 18h.01"/>',
  "doc.on.doc":
    '<rect x="8.5" y="8.5" width="11" height="12" rx="2"/><path d="M15.5 5.5v-.5a1.5 1.5 0 0 0-1.5-1.5H6A1.5 1.5 0 0 0 4.5 5v10A1.5 1.5 0 0 0 6 16.5h.5"/>',
  terminal:
    '<rect x="3.5" y="5" width="17" height="14" rx="2"/><path d="M7.5 10l2.5 2-2.5 2M12.5 14.5h4"/>',
  trash: '<path d="M5 7h14M10 4h4M7 7l1 13h8l1-13M10 11v5M14 11v5"/>',
  pencil: '<path d="M15.5 5.5l3 3L8 19H5v-3z"/>',
  ellipsis: '<path d="M6 12h.01M12 12h.01M18 12h.01" stroke-width="2.6"/>',
  "lock.shield":
    '<path d="M12 3.2l7 2.8v5.2c0 4.4-2.9 8.3-7 9.6-4.1-1.3-7-5.2-7-9.6V6z"/><path d="M9 12l2.2 2.2L15.5 10"/>',
  "lock.shield.fill":
    '<path d="M12 3.2l7 2.8v5.2c0 4.4-2.9 8.3-7 9.6-4.1-1.3-7-5.2-7-9.6V6z" fill="currentColor"/><rect x="9.5" y="11" width="5" height="4" rx=".8" fill="var(--color-page)" stroke="none"/><path d="M10.6 11V9.8a1.4 1.4 0 0 1 2.8 0V11" stroke="var(--color-page)"/>',
  wifi: '<path d="M2.5 9.5a13.5 13.5 0 0 1 19 0M5.5 13a9 9 0 0 1 13 0M8.6 16.4a4.8 4.8 0 0 1 6.8 0M12 19.8h.01"/>',
  "arrow.down.circle":
    '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5v9M8.5 13l3.5 3.5 3.5-3.5"/>',
  "slider.horizontal.3":
    '<path d="M4 7h9M17 7h3M4 12h3M11 12h9M4 17h11M19 17h1"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="17" r="2"/>',
  sparkle:
    '<path d="M12 4l1.8 5.2L19 11l-5.2 1.8L12 18l-1.8-5.2L5 11l5.2-1.8z"/>',
  "person.crop.circle":
    '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="10" r="3"/><path d="M6.5 18.2a6.5 6.5 0 0 1 11 0"/>',
};

drawings["hand.raised.fill"] = drawings["hand.raised"];

const strokes: Record<Weight, number> = {
  regular: 1.7,
  medium: 1.9,
  semibold: 2.1,
  bold: 2.4,
};

// The size each symbol draws at, which the page learns from its image and
// keeps, so the next launch lays icons out at once.
const sizesKey = "symbol-sizes";
const sizes: Record<string, [number, number]> = JSON.parse(
  localStorage.getItem(sizesKey) || "{}",
);
const loading = new Set<string>();
const missing = new Set<string>();
const subscribers = new Set<() => void>();
let measured = 0;

// scale is the symbols' pixels per point: the screen's, which zooming the
// page raises, so they're drawn again sharp when it changes, as when the
// window moves to another screen.
let scale = pixels();
function pixels() {
  return Math.min(8, Math.max(2, Math.ceil(devicePixelRatio)));
}
function watchScale() {
  matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener(
    "change",
    () => {
      scale = pixels();
      changed();
      watchScale();
    },
    { once: true },
  );
}
if (symbols) watchScale();

function changed() {
  measured++;
  for (const s of subscribers) s();
}

// measure learns a symbol's size from its image: key is the symbol at
// any scale, and src the image at this one.
function measure(key: string, src: string, at: number) {
  if (loading.has(key)) return;
  loading.add(key);
  const img = new Image();
  img.onload = () => {
    sizes[key] = [img.naturalWidth / at, img.naturalHeight / at];
    localStorage.setItem(sizesKey, JSON.stringify(sizes));
    changed();
  };
  // A symbol this Mac doesn't know is a sparkle.
  img.onerror = () => {
    missing.add(key);
    changed();
  };
  img.src = src;
}

function useMeasured() {
  return useSyncExternalStore(
    (s) => {
      subscribers.add(s);
      return () => subscribers.delete(s);
    },
    () => measured,
  );
}

export function Icon({
  name,
  size = 13,
  weight = "regular",
  className = "",
}: {
  name: string;
  size?: number;
  weight?: Weight;
  className?: string;
}) {
  useMeasured();
  if (name === "drawer") return <Drawer size={size} className={className} />;
  if (name === "ghost") return <Ghost size={size} className={className} />;
  if (symbols) {
    const symbol = (n: string) =>
      `ollama-app://app/symbol/${encodeURIComponent(n)}?size=${size}&weight=${weight}`;
    let key = symbol(name);
    if (missing.has(key)) key = symbol("sparkle");
    const url = `${key}&scale=${scale}`;
    const known = sizes[key];
    if (!known) measure(key, url, scale);
    const [w, h] = known ?? [size, size];
    return (
      <span
        aria-hidden
        className={`inline-block shrink-0 bg-current align-middle ${className}`}
        style={{
          width: w,
          height: h,
          maskImage: `url("${url}")`,
          WebkitMaskImage: `url("${url}")`,
          maskSize: known ? "100% 100%" : "contain",
          WebkitMaskSize: known ? "100% 100%" : "contain",
          maskRepeat: "no-repeat",
          WebkitMaskRepeat: "no-repeat",
          maskPosition: "center",
          WebkitMaskPosition: "center",
        }}
      />
    );
  }
  const px = Math.round(size * 1.2);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokes[weight]}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className={`shrink-0 ${className}`}
      dangerouslySetInnerHTML={{ __html: drawings[name] ?? drawings.sparkle }}
    />
  );
}

// Drawer is the drawer button's icon: a rounder sidebar.
function Drawer({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <rect x="3" y="5" width="18" height="14" rx="4.5" />
      <path d="M8.25 9.5v5" />
    </svg>
  );
}

// Llama is Ollama's own drawing of its llama, as on ollama.com: its head
// and its eyes, in the color of the text. size is its height.
export function Llama({
  size,
  className = "",
}: {
  size: number;
  className?: string;
}) {
  return (
    <svg
      height={size}
      width={Math.round((size * 2244) / 2964)}
      viewBox="580 218 2244 2964"
      fill="currentColor"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <path d="M1071 221C1043 225 1010 240 986 258C916 311 861 426 838 568C829 621 823 696 823 753C823 820 831 906 842 965C845 979 846 990 845 991C844 992 834 1000 822 1010C782 1042 736 1091 705 1136C644 1221 605 1319 589 1424C583 1466 581 1550 586 1591C597 1688 626 1769 676 1843L692 1867L687 1875C654 1931 626 2011 613 2089C602 2150 601 2166 601 2248C601 2331 602 2347 612 2404C623 2473 647 2545 674 2594C682 2609 704 2642 706 2644C707 2644 705 2652 701 2661C670 2728 644 2817 633 2892C625 2944 624 2960 624 3014C624 3083 628 3117 643 3172L645 3180H736H827L821 3169C784 3101 781 2975 812 2849C827 2790 843 2748 874 2689L892 2653V2631C892 2611 892 2608 885 2595C880 2585 873 2576 861 2564C840 2544 826 2523 814 2497C761 2384 751 2215 788 2072C803 2012 828 1958 855 1929C873 1909 882 1887 882 1864C882 1840 874 1820 855 1799C800 1741 766 1669 754 1586C737 1468 768 1339 839 1237C909 1136 1006 1072 1115 1055C1140 1051 1185 1051 1211 1056C1239 1061 1256 1059 1274 1051C1296 1040 1307 1027 1320 998C1332 971 1340 957 1364 927C1393 891 1421 866 1466 837C1517 803 1575 779 1633 767C1654 763 1664 763 1703 763C1742 763 1752 763 1773 767C1858 785 1942 828 2009 891C2024 904 2058 947 2069 965C2074 972 2081 987 2086 998C2099 1027 2110 1040 2132 1051C2149 1059 2167 1061 2194 1056C2236 1049 2269 1050 2310 1058C2451 1087 2574 1203 2628 1359C2676 1495 2662 1638 2592 1748C2580 1766 2568 1781 2551 1799C2514 1839 2514 1888 2551 1929C2611 1996 2649 2159 2638 2304C2630 2399 2606 2484 2572 2532C2566 2541 2554 2555 2545 2564C2533 2576 2526 2585 2521 2595C2514 2608 2514 2611 2514 2631V2653L2532 2689C2563 2748 2579 2790 2593 2849C2625 2973 2622 3097 2586 3167C2583 3173 2581 3178 2581 3179C2581 3180 2621 3180 2671 3180H2761L2763 3171C2765 3166 2767 3159 2768 3154C2770 3145 2775 3117 2779 3091C2782 3064 2782 2965 2779 2936C2765 2828 2742 2742 2705 2661C2701 2652 2699 2644 2699 2644C2700 2643 2706 2635 2713 2625C2759 2555 2788 2467 2802 2350C2806 2318 2806 2180 2802 2149C2792 2070 2780 2016 2759 1961C2751 1939 2728 1890 2719 1875L2714 1867L2730 1843C2780 1769 2808 1688 2820 1591C2825 1550 2823 1466 2817 1424C2800 1318 2761 1221 2701 1136C2669 1091 2624 1042 2584 1010C2572 1000 2562 992 2561 991C2560 990 2561 979 2564 965C2589 831 2588 664 2561 533C2538 419 2496 329 2441 277C2397 235 2352 217 2299 220C2176 228 2077 369 2038 592C2031 628 2026 670 2026 681C2026 686 2025 689 2024 689C2023 689 2015 685 2006 680C1911 624 1806 594 1703 594C1600 594 1495 624 1400 680C1391 685 1383 689 1382 689C1381 689 1380 686 1380 681C1380 669 1374 626 1368 592C1332 392 1251 259 1143 226C1128 221 1086 218 1071 221ZM1107 394C1137 418 1171 487 1191 565C1194 579 1198 595 1199 601C1200 607 1203 620 1204 630C1213 675 1217 723 1217 783L1217 841L1203 863L1188 885H1154C1114 885 1074 890 1036 900C1022 903 1009 907 1007 908C1003 908 1002 907 1000 890C987 795 988 690 1002 603C1017 506 1052 418 1087 392C1096 386 1097 386 1107 394ZM2319 392C2340 408 2363 449 2380 502C2415 607 2424 752 2406 890C2404 907 2403 908 2399 908C2397 907 2383 903 2370 900C2332 890 2292 885 2252 885H2218L2203 863L2188 841L2189 783C2189 700 2197 636 2215 564C2234 487 2269 418 2299 394C2309 386 2310 386 2319 392Z" />
      <path d="M1670 1462C1624 1466 1611 1468 1589 1473C1553 1480 1505 1497 1472 1513C1356 1570 1276 1664 1251 1774C1247 1795 1246 1803 1246 1839C1246 1875 1247 1883 1251 1904C1284 2047 1416 2153 1586 2172C1623 2176 1783 2176 1820 2172C1957 2156 2074 2082 2127 1978C2141 1950 2148 1932 2154 1904C2159 1883 2160 1875 2160 1839C2160 1803 2159 1795 2154 1774C2119 1615 1964 1490 1775 1466C1751 1463 1686 1460 1670 1462ZM1749 1578C1813 1584 1876 1607 1927 1641C1954 1659 1993 1698 2010 1723C2030 1754 2042 1785 2047 1824C2050 1841 2048 1855 2042 1883C2032 1926 2001 1970 1959 2001C1939 2015 1899 2036 1874 2044C1827 2059 1796 2062 1686 2061C1614 2061 1601 2060 1581 2056C1510 2043 1455 2015 1414 1972C1382 1938 1367 1906 1359 1855C1355 1832 1362 1793 1376 1760C1392 1720 1436 1670 1479 1641C1528 1608 1594 1584 1654 1578C1677 1575 1726 1575 1749 1578Z" />
      <path d="M1622 1733C1606 1742 1594 1764 1598 1780C1601 1798 1617 1815 1641 1830C1654 1838 1655 1839 1656 1847C1656 1852 1654 1865 1652 1877C1650 1889 1648 1901 1648 1904C1648 1913 1656 1928 1665 1936C1673 1942 1675 1942 1697 1943C1717 1943 1721 1943 1729 1939C1750 1929 1755 1910 1748 1874C1741 1844 1743 1840 1759 1831C1775 1821 1793 1804 1798 1792C1809 1770 1799 1744 1777 1733C1771 1730 1764 1729 1754 1729C1739 1729 1729 1732 1711 1744L1700 1750L1694 1746C1667 1730 1662 1729 1645 1729C1634 1729 1627 1730 1622 1733Z" />
      <ellipse cx="1130" cy="1598" rx="112" ry="115" />
      <ellipse cx="2275" cy="1598" rx="112" ry="115" />
    </svg>
  );
}

// Ghost is incognito's icon, the app's own, as SF Symbols has no ghost: a
// round head, a wavy hem, and two eyes.
function Ghost({ size, className }: { size: number; className: string }) {
  const px = Math.round(size * 1.3);
  return (
    <svg
      width={px}
      height={px}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.7}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      className={`shrink-0 ${className}`}
    >
      <path d="M5 19.5V11a7 7 0 0 1 14 0v8.5c-.8.9-1.6.9-2.33 0s-1.56-.9-2.34 0-1.55.9-2.33 0-1.55-.9-2.33 0-1.56.9-2.34 0S5.8 18.6 5 19.5z" />
      <ellipse
        cx="9.6"
        cy="11.2"
        rx="1.05"
        ry="1.45"
        fill="currentColor"
        stroke="none"
      />
      <ellipse
        cx="14.4"
        cy="11.2"
        rx="1.05"
        ry="1.45"
        fill="currentColor"
        stroke="none"
      />
    </svg>
  );
}
