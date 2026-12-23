// Perspective is served entirely from the pinned local distribution.
import perspective from './vendor/perspective/perspective/perspective.js';
import './vendor/perspective/viewer/perspective-viewer.js';
import './vendor/perspective/datagrid/perspective-viewer-datagrid.js';
import './vendor/perspective/d3fc/perspective-viewer-d3fc.js';

const resources = new WeakMap();

/** Render server-prepared comparison facts in a Perspective viewer.
 * A saved layout is the object returned by saveDashboard.
 */
export async function renderDashboard(element, rows, layout = null) {
  if (!Array.isArray(rows)) throw new TypeError('Comparison rows must be an array');
  await clearDashboard(element);
  if (!rows.length) {
    element.textContent = 'No eligible measurements in this comparison.';
    return null;
  }
  const viewer = document.createElement('perspective-viewer');
  viewer.setAttribute('theme', 'Pro Light');
  viewer.style.display = 'block';
  viewer.style.width = '100%';
  viewer.style.height = '560px';
  element.replaceChildren(viewer);
  const worker = perspective.worker();
  let table;
  try {
    // Vue wraps fetched data in reactive proxies, which cannot cross the worker
    // boundary. Perspective columns are scalar, so serialize structured metadata.
    const plainRows = JSON.parse(JSON.stringify(rows)).map(row =>
      Object.fromEntries(Object.entries(row).map(([key, value]) =>
        [key, value !== null && typeof value === 'object' ? JSON.stringify(value) : value]))
    );
    table = await worker.table(plainRows);
    await viewer.load(table);
    const metric = plainRows.every(r => 'expected' in r && 'value' in r && 'eligible' in r);
    if (metric) {
      await viewer.restore({
        filter: [['eligible', '==', true]],
        ...layout,
        aggregates: {...layout?.aggregates, value: ['weighted mean', 'expected']}
      });
    } else if (layout) await viewer.restore(layout);
    resources.set(element, {viewer, table, worker});
    return viewer;
  } catch (error) {
    if (table) await table.delete().catch(() => {});
    if (worker.terminate) await worker.terminate();
    viewer.remove();
    throw error;
  }
}

/** Return Perspective's serializable configuration for persistent views. */
export async function saveDashboard(element) {
  const resource = resources.get(element);
  if (!resource) throw new Error('No comparison is currently displayed');
  return resource.viewer.save();
}

export async function clearDashboard(element) {
  const resource = resources.get(element);
  if (resource) {
    resources.delete(element);
    await resource.viewer.delete();
    await resource.table.delete();
    if (resource.worker.terminate) await resource.worker.terminate();
  }
  element.replaceChildren();
}
