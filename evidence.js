(includeProfiles = false) => {
    const clean = text => (text || '').replace(/\s+/g, ' ').trim();
    const excluded = 'script, style, template, noscript, svg, canvas, iframe, [hidden], [inert], [aria-hidden="true"], [role="dialog"]';
    const headingSelector = 'h1, h2, h3, h4, h5, h6, [role="heading"]';
    const rendered = el => {
        const style = getComputedStyle(el);
        return style.display !== 'none' && !['hidden', 'collapse'].includes(style.visibility) &&
            style.opacity !== '0' && style.contentVisibility !== 'hidden';
    };
    const linkFor = el => {
        const href = el.getAttribute('href');
        if (!href || !el.getClientRects().length || el.closest(excluded) || !rendered(el)) return null;
        try {
            const url = new URL(href, document.baseURI);
            return {
                url: url.href,
                text: (clean(el.innerText) || clean(el.getAttribute('aria-label')) ||
                    clean(el.querySelector('img[alt]')?.alt) || clean(el.title)).slice(0, 250),
                in_navigation: Boolean(el.closest('nav, [role="navigation"], header, footer')),
            };
        } catch {
            return null;
        }
    };
    const kindFor = el => {
        if (el.matches('blockquote, figure, article, [role="article"], [role="listitem"], li, tr, [role="row"], [itemscope][itemtype$="/Person"]')) {
            return 'card';
        }
        const hints = `${el.id} ${el.getAttribute('class') || ''} ${el.getAttribute('data-testid') || ''}`;
        if (/\b(card|testimonial|profile|quote|team-member|person)(?=$|\s|[-_])/i.test(hints) &&
            !/\b(cards|grid|list|wrapper|carousel|container)\b/i.test(hints)) return 'card';
        if (el.matches('div, section') && el.children.length >= 2 && el.children.length <= 8) {
            const [name, caption] = [...el.children].filter(rendered).map(child => clean(child.innerText));
            if (name && caption && /^\p{Lu}[\p{L}'’.-]*(?:\s+\p{Lu}[\p{L}'’.-]*){1,4}$/u.test(name) &&
                caption.length <= 90 && /\b(?:chief|ceo|cto|cfo|president|founder|director|head of|officer)\b/i.test(caption)) {
                // A following social row is part of this biography's document outline.
                const social = el.nextElementSibling;
                if (social?.querySelector('a[href*="linkedin.com/in/"]') && !social.querySelector(headingSelector)) return '';
                return 'card';
            }
            const quoted = [...el.children].some(child => {
                const byline = child.nextElementSibling;
                if (!byline || !rendered(child) || !rendered(byline)) return false;
                const semanticQuote = child.matches('blockquote');
                if (!semanticQuote && !/^\s*['"“‘]/.test(child.textContent)) return false;
                const quote = clean(child.innerText);
                const attribution = clean(byline.innerText);
                return (semanticQuote || /^['"“‘].{45,}['"”’]$/.test(quote)) &&
                    attribution.length > 0 && attribution.length <= 200;
            });
            if (quoted) return 'card';
        }
        if (el.matches('main, [role="main"], section, [role="region"], aside, footer')) return 'section';
        if (el.matches('div, a') && el.children.length > 0) {
            const own = el.getAttribute('class') || '';
            const similar = [el.previousElementSibling, el.nextElementSibling].some(sibling =>
                sibling?.tagName === el.tagName && (sibling.getAttribute('class') || '') === own &&
                sibling.children.length > 0);
            if (similar) {
                const layout = getComputedStyle(el.parentElement).display;
                if (layout.includes('grid') || el.querySelector(`${headingSelector}, blockquote, cite, img, a[href]`) ||
                    (layout.includes('flex') && el.children.length >= 2)) return 'card';
            }
        }
        return '';
    };
    const scopeLabel = (el, kind) => {
        const aria = clean(el.getAttribute('aria-label') ||
            document.getElementById(el.getAttribute('aria-labelledby') || '')?.innerText);
        if (aria) return aria.slice(0, 250);
        if (kind !== 'card') return '';
        if (el.matches('tr, [role="row"]')) {
            return clean(el.querySelector('th[scope="row"], td, [role="rowheader"], [role="cell"]')?.innerText).slice(0, 100);
        }
        const [first, ...rest] = (el.innerText || '').split('\n').map(clean).filter(Boolean);
        return first?.length <= 100 && rest.length && !/^['"“‘]/.test(first) ? first : '';
    };
    const blocks = [];
    const links = [];
    let scanned = 0;
    let active = null;
    const blockFor = (owner, outline, link = null) => {
        if (!active || active.owner !== owner || active.outline !== outline) {
            active = {owner, outline, text: [], links: []};
            blocks.push(active);
        }
        if (link && !active.links.includes(link)) active.links.push(link);
        return active;
    };
    const walk = (el, incomingOutline, parent, ignored, depth, enclosingLink) => {
        if (++scanned > 20000 || depth > 128 || el.matches(excluded) || !rendered(el)) return incomingOutline;
        // Collect links in chrome before deciding whether the text belongs in evidence.
        const nav = ignored || el.matches('nav, [role="navigation"], [role="banner"]') ||
            (el.matches('header') && !el.closest('main, section, article'));
        const link = el.matches('a[href]') ? linkFor(el) : null;
        const associated = link || enclosingLink;
        if (link) links.push(link);

        const kind = nav ? '' : kindFor(el);
        // A quote inside a testimonial card belongs with its author and attribution.
        const quoteInCard = parent.kind === 'card' && el.matches('blockquote, figure');
        const owner = kind && !quoteInCard ? {
            kind, label: scopeLabel(el, kind), isFooter: parent.isFooter || el.matches('footer'),
        } : parent;
        let outline = incomingOutline;
        if (!nav && el.matches(headingSelector) && el.getClientRects().length) {
            const level = Number(el.getAttribute('aria-level') || el.tagName[1]) || 2;
            const heading = clean(el.innerText).slice(0, 250);
            if (heading) outline = [...outline.filter(item => item.level < level), {level, heading}];
            for (const anchor of el.querySelectorAll('a[href]')) {
                const anchorLink = linkFor(anchor);
                if (anchorLink) {
                    links.push(anchorLink);
                    blockFor(owner, outline, anchorLink);
                }
            }
            return owner === parent ? outline : incomingOutline;
        }
        if (link && (!nav || /^(mailto:)|linkedin\.com\//i.test(link.url))) {
            blockFor(owner, outline, link);
        }
        for (const node of el.childNodes) {
            if (scanned > 20000) break;
            if (node.nodeType === Node.ELEMENT_NODE) {
                outline = walk(node, outline, owner, nav, depth + 1, associated);
            } else if (!nav && node.nodeType === Node.TEXT_NODE) {
                const value = clean(node.textContent);
                if (!value) continue;
                const range = document.createRange();
                range.selectNodeContents(node);
                if (range.getClientRects().length) blockFor(owner, outline, associated).text.push(value.slice(0, 3000));
            }
        }
        return owner === parent ? outline : incomingOutline;
    };
    if (document.body) walk(document.body, [], {kind: 'section', label: '', isFooter: false}, false, 0, null);
    if (includeProfiles) {
        // Public Person metadata only corroborates a name already present in a visible bio or card.
        const normalizeName = value => typeof value === 'string' ? clean(value).normalize('NFKC').toLowerCase() : '';
        for (const script of [...document.querySelectorAll('script[type="application/ld+json"]')].slice(0, 24)) {
            if (script.textContent.length > 80000) continue;
            let root;
            try { root = JSON.parse(script.textContent); } catch { continue; }
            const nodes = Array.isArray(root) ? root : (Array.isArray(root?.['@graph']) ? root['@graph'] : [root]);
            const people = nodes.slice(0, 64);
            for (const org of people.slice()) {
                const types = Array.isArray(org?.['@type']) ? org['@type'] : [org?.['@type']];
                if (!types.some(type => /^(?:https?:\/\/schema\.org\/)?Organization$/.test(type))) continue;
                try { if (new URL(org.url).hostname !== location.hostname) continue; } catch { continue; }
                for (const relation of [org.founder, org.employee]) {
                    people.push(...(Array.isArray(relation) ? relation : [relation]).slice(0, 16));
                }
            }
            for (const person of people.slice(0, 128)) {
                const types = Array.isArray(person?.['@type']) ? person['@type'] : [person?.['@type']];
                const name = normalizeName(person?.name);
                if (!name || !types.some(type => ['Person', 'https://schema.org/Person', 'http://schema.org/Person'].includes(type))) continue;
                const witnesses = blocks.filter(block => block.text.length && !block.owner.isFooter &&
                    ((block.owner.kind === 'card' && normalizeName(block.owner.label) === name) ||
                    normalizeName(block.outline.at(-1)?.heading) === name));
                if (witnesses.length !== 1) continue;
                const sameAs = Array.isArray(person.sameAs) ? person.sameAs : [person.sameAs];
                for (const value of sameAs.slice(0, 12)) {
                    if (typeof value !== 'string' || !/^https:\/\/(?:[a-z0-9-]+\.)?linkedin\.com\/in\//i.test(value)) continue;
                    const link = {url: value, text: clean(person.name), in_navigation: false};
                    witnesses[0].links.push(link);
                    links.push(link);
                }
            }
        }
    }
    return {
        links,
        blocks: blocks.map(({owner, outline, text, links}) => ({
            context_kind: owner.kind,
            context_label: owner.label,
            is_footer: owner.isFooter,
            headings: outline.map(item => item.heading),
            text: clean(text.join(' ')).slice(0, 10000),
            links,
        })),
    };
}
