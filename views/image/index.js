(function () {
  const $ = (id) => document.getElementById(id);
  let bridge = window.AstrBotPluginView || null;
  let stepMin = 1, stepMax = 50;
  let guidMin = 1, guidMax = 20;
  let currentModel = '';
  let selectedTestLoras = [];
  let selectedTestLoraWeights = {};
  let selectedModel = null;
  let browsingLoras = false;
  let catalogScope = null;
  let catalogPage = 1;
  let catalogQuery = '';
  let catalogRequest = 0;
  let modelVersions = [];
  const discoveredVersions = new Map();
  const DRAFT_FIELDS = {
    prompt: 'prompt', negative_prompt: 'negative', size: 'size',
    steps: 'steps', guidance: 'guidance', seed: 'seed',
  };
  let workbenchReady = false;
  let draftRevision = 0;
  let lastResultId = null;
  let lastResultSummary = '';
  let workbenchJob = null;
  let workbenchPoll = null;
  let activeTab = 'test';
  let bridgeReady = false;
  let historyPage = 1;
  let historyPages = 1;
  let historyLoading = false;
  let historyDetailRequest = 0;
  const historySizeKey = 'astrbot_plugin_modelscope_image_history_size';
  let historySize = 10;
  let historyItems = [];
  let pendingDeletion = [];
  let deletingHistory = false;
  let providerRows = [];
  const collapsedProviders = new Set();
  let defaultProvider = 'modelscope';
  let providerProtocols = {};
  let providerLimit = 8;
  let apiProviders = [];
  let apiProtocol;
  let defaultTimeoutSeconds = 280;
  let apiWorkbenchReady = false;
  let apiRestoring = false;
  let apiRevision = 0;
  let apiResultId = null;
  let apiPoll = null;
  let apiRunning = false;
  let apiSubmitting = false;
  let apiFetching = false;
  let apiStatusRequest = 0;
  let apiResultSummary = '';
  let apiResultReference = null;
  let apiReferences = [];
  let referenceLimit = 4;
  let referenceMaxBytes = 20 * 1024 * 1024;
  let imagiflyUrl = '';
  let imagiflyReferenceMaxBytes = 10 * 1024 * 1024;
  const imagiflyModels = '/v1/images/models';
  const ratios = ['1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9'];
  const qualityLabels = { auto: '自动', low: '低', medium: '中', high: '高' };
  const imagiflyQualityLabels = { standard: '标准', high: '高' };
  const qualityLabel = (value) => qualityLabels[value] || imagiflyQualityLabels[value];
  const apiDraftFields = {
    provider_id: 'api_provider', prompt: 'api_prompt', size: 'api_size',
    aspect: 'api_aspect', quality: 'api_quality', timeout_seconds: 'api_timeout',
    operation: 'api_operation', steps: 'api_steps', negative_prompt: 'api_negative',
  };

  let sizePresets = [];

  // ── Tab 切换 ────────────────────────────────────────
  const TAB_STORAGE_KEY = 'astrbot_plugin_modelscope_image_active_tab';

  function showTab(name) {
    activeTab = name;
    document.querySelectorAll('.tab').forEach((t) => {
      t.classList.toggle('active', t.dataset.tab === name);
    });
    document.querySelectorAll('.panel').forEach((p) => {
      p.classList.toggle('active', p.dataset.panel === name);
    });
    try { localStorage.setItem(TAB_STORAGE_KEY, name); } catch (_) {}
    if (name === 'history' && bridgeReady) loadHistory(historyPage);
    if (name === 'api' && bridgeReady) restoreApiWorkbench();
  }

  function unwrap(resp) {
    if (resp && resp.status === 'ok' && Object.prototype.hasOwnProperty.call(resp, 'data')) {
      return resp.data;
    }
    if (resp && resp.status === 'error') {
      throw new Error(resp.message || '请求失败');
    }
    return resp || {};
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function setMeta(el, msg, kind) {
    const node = $(el);
    node.textContent = msg;
    node.className = 'meta' + (kind ? ' ' + kind : '');
  }

  const historySources = { workbench: '工作台', command: '聊天命令 /mdi', tool: 'LLM 工具' };
  const historyDate = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'short' });

  function historyStatus(id, message, kind = '') {
    setMeta(id, message, kind);
    $(id).hidden = !message;
  }

  function renderHistory(items) {
    const cards = items.map((item, index) => {
      const tile = document.createElement('article');
      tile.className = 'history-tile';
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'history-card';
      card.setAttribute('aria-haspopup', 'dialog');
      const thumbnail = document.createElement('img');
      thumbnail.alt = '';
      thumbnail.loading = 'lazy';
      thumbnail.src = 'data:image/webp;base64,' + item.thumbnail_b64;
      const caption = document.createElement('span');
      const time = document.createElement('strong');
      time.textContent = historyDate.format(item.created_at);
      const info = document.createElement('small');
      info.textContent = [historySources[item.source], item.size].filter(Boolean).join(' · ');
      caption.append(time, info);
      card.append(thumbnail, caption);
      card.addEventListener('click', () => openHistoryDetail(item.id));
      const check = document.createElement('input');
      check.type = 'checkbox';
      check.value = item.id;
      check.setAttribute('aria-label', '选择第 ' + (index + 1) + ' 张图片');
      check.addEventListener('change', updateHistorySelection);
      const label = document.createElement('label');
      label.className = 'history-check';
      label.append(check);
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'history-remove';
      remove.textContent = '删除';
      remove.setAttribute('aria-label', '删除第 ' + (index + 1) + ' 张图片');
      remove.addEventListener('click', () => confirmHistoryDeletion([item.id]));
      tile.append(card, label, remove);
      return tile;
    });
    $('history_grid').replaceChildren(...cards);
  }

  function selectedHistory() {
    return Array.from($('history_grid').querySelectorAll('input:checked'), (box) => box.value);
  }

  function updateHistorySelection() {
    const count = selectedHistory().length;
    $('history_all').checked = count > 0 && count === historyItems.length;
    $('history_all').indeterminate = count > 0 && count < historyItems.length;
    $('history_count').textContent = '已选 ' + count + ' 张';
    $('history_delete_selected').disabled = historyLoading || !count;
  }

  function renderHistoryPages() {
    $('history_numbers').replaceChildren(...Array.from({ length: historyPages }, (_, index) => {
      const page = index + 1;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'ghost';
      button.textContent = String(page);
      button.setAttribute('aria-label', '第 ' + page + ' 页');
      if (page === historyPage) button.setAttribute('aria-current', 'page');
      button.addEventListener('click', () => loadHistory(page));
      return button;
    }));
  }

  function updateHistoryControls() {
    $('history_refresh').disabled = historyLoading;
    $('history_page_size').disabled = historyLoading;
    $('history_all').disabled = historyLoading;
    $('history_grid').inert = historyLoading;
    for (const button of $('history_numbers').children) {
      button.disabled = historyLoading || button.hasAttribute('aria-current');
    }
    $('history_prev').disabled = historyLoading || historyPage <= 1;
    $('history_next').disabled = historyLoading || historyPage >= historyPages;
    updateHistorySelection();
  }

  async function loadHistory(page, size = historySize, notice = '', kind = '') {
    if (historyLoading) return;
    historyLoading = true;
    updateHistoryControls();
    historyStatus('history_status', '正在读取图片历史…', 'busy');
    try {
      const data = unwrap(await bridge.apiGet('page/history', { page, page_size: size }));
      historySize = data.page_size || size;
      try { localStorage.setItem(historySizeKey, String(historySize)); } catch (_) {}
      historyItems = data.items;
      renderHistory(data.items);
      historyPage = data.page;
      historyPages = data.pages;
      renderHistoryPages();
      $('history_page').textContent = `第 ${historyPage} / ${historyPages} 页 · 共 ${data.total} 张`;
      $('history_selection').hidden = !data.total;
      $('history_pages').hidden = data.total === 0;
      historyStatus('history_status', notice + (data.total ? '' : '暂无历史图片。'), kind);
    } catch (error) {
      historyStatus('history_status', notice + '读取图片历史失败：' + (error.message || '请重试'), 'err');
    } finally {
      historyLoading = false;
      $('history_page_size').value = String(historySize);
      updateHistoryControls();
    }
  }

  function confirmHistoryDeletion(ids) {
    if (!ids.length || historyLoading || deletingHistory) return;
    pendingDeletion = ids;
    $('history_confirm_title').textContent = '删除 ' + ids.length + ' 张历史图片？';
    $('history_confirm_text').textContent = '将从共享历史中永久删除所选原图、缩略图和生成参数。此操作无法撤销。';
    historyStatus('history_confirm_status', '');
    $('history_confirm').showModal();
  }

  async function deleteHistory() {
    if (!pendingDeletion.length || deletingHistory) return;
    deletingHistory = true;
    $('history_cancel').disabled = $('history_confirm_delete').disabled = true;
    historyStatus('history_confirm_status', '正在删除…', 'busy');
    try {
      const data = unwrap(await bridge.apiPost('page/history/delete', { ids: pendingDeletion }));
      const removed = new Set([...data.deleted, ...data.missing]);
      $('history_confirm').close();
      if ($('history_dialog').open && removed.size) $('history_dialog').close();
      if (apiResultReference && removed.has(apiResultReference.id)) {
        apiResultReference = { type: 'upload', data: apiResultReference.preview.split(',')[1],
          preview: apiResultReference.preview, name: '当前生成结果' };
      }
      apiReferences = apiReferences.filter((item) => !removed.has(item.id));
      renderApiReferences();
      historyItems = historyItems.filter((item) => !removed.has(item.id));
      renderHistory(historyItems);
      let notice = `已删除 ${data.deleted.length} 张。`;
      if (data.missing.length) notice += `${data.missing.length} 张已不存在。`;
      if (data.failed.length) notice += `${data.failed.length} 张删除失败，请重试。`;
      if ($('history_dialog').open) historyStatus('history_detail_status', notice, 'err');
      await loadHistory(historyPage, historySize, notice, data.failed.length ? 'err' : 'ok');
    } catch (error) {
      historyStatus('history_confirm_status', error.message || '删除失败，请重试。', 'err');
    } finally {
      deletingHistory = false;
      $('history_cancel').disabled = $('history_confirm_delete').disabled = false;
    }
  }

  function renderHistoryDetail(data) {
    const params = data.params;
    const loras = (params.loras || []).map((id) => {
      const weight = params.lora_weights?.[id];
      return weight == null ? id : `${id}（权重 ${weight}）`;
    });
    const fields = [
      ['生成时间', historyDate.format(data.created_at)],
      ['来源', historySources[data.source]],
      ['绘图接口', params.provider],
      ['协议', params.protocol],
      ['模型', params.model],
      ['绘图工具模型', params.image_model],
      ['生成方式', { edit: '修改图片', reference: '参考图生图' }[params.operation]],
      ['参考图张数', params.reference_count],
      ['尺寸', params.size],
      ['请求尺寸或比例', params.requested_size],
      ['请求宽高比', params.requested_aspect],
      ['画质', qualityLabel(params.quality) || params.quality],
      ['采样步数', params.steps],
      ['引导系数（CFG）', params.guidance],
      ['随机种子', params.seed],
      ['LoRA', params.loras ? loras.join('\n') : undefined],
      ['正向提示词', data.prompt],
      ['负向提示词', params.negative_prompt],
    ];
    const terms = fields.filter(([label, value]) => value !== undefined ||
      ['生成时间', '来源', '模型', '尺寸', '正向提示词'].includes(label)).flatMap(([label, value]) => {
      const term = document.createElement('dt');
      const description = document.createElement('dd');
      term.textContent = label;
      description.textContent = value == null || value === '' ? '无' : value;
      return [term, description];
    });
    $('history_params').replaceChildren(...terms);
    const source = 'data:' + data.mime + ';base64,' + data.image_b64;
    $('history_image').src = source;
    const download = $('history_download');
    const extension = data.mime === 'image/jpeg' ? 'jpg' : data.mime === 'image/webp' ? 'webp' : 'png';
    download.href = source;
    download.download = 'modelscope-' + data.id + '.' + extension;
    $('history_delete').onclick = () => confirmHistoryDeletion([data.id]);
    $('history_reference').onclick = () => {
      if (!addApiReference({ type: 'history', id: data.id, preview: source, name: '历史图片' })) {
        historyStatus('history_detail_status', '参考图已达上限，请在 API 生图页移除一张后再试。', 'err');
        return;
      }
      if ($('api_operation').value === 'generate') $('api_operation').value = 'reference';
      $('history_dialog').close();
      showTab('api');
      syncApiFields();
    };
    $('history_detail').hidden = false;
  }

  async function openHistoryDetail(id) {
    const dialog = $('history_dialog');
    const current = ++historyDetailRequest;
    $('history_detail').hidden = true;
    historyStatus('history_detail_status', '正在读取图片详情…', 'busy');
    dialog.showModal();
    try {
      const data = unwrap(await bridge.apiGet('page/history/detail', { id }));
      if (!dialog.open || current !== historyDetailRequest) return;
      renderHistoryDetail(data);
      historyStatus('history_detail_status', '');
    } catch (error) {
      if (!dialog.open || current !== historyDetailRequest) return;
      historyStatus('history_detail_status', error.message || '读取图片详情失败。', 'err');
    }
  }

  function modelElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }

  function addModelCover(container, model) {
    if (!model.cover_url) return;
    const cover = modelElement('img', 'model-cover');
    cover.alt = '';
    cover.loading = 'lazy';
    cover.referrerPolicy = 'no-referrer';
    cover.addEventListener('error', () => cover.remove(), { once: true });
    cover.src = model.cover_url;
    container.append(cover);
  }

  function renderModelSelection() {
    const summary = $('model_selected');
    summary.replaceChildren();
    $('model_confirm').disabled = !selectedModel || (
      browsingLoras && (!catalogScope || loraEntries.length >= loraMaxEntries)
    );
    if (!selectedModel) {
      summary.append(modelElement('p', '', browsingLoras ? '点击卡片选择要添加的 LoRA。' : '点击卡片选择一个绘图模型。'));
      return;
    }
    const picked = modelElement('div', 'model-picked');
    addModelCover(picked, selectedModel);
    const details = document.createElement('div');
    details.append(modelElement('strong', '', selectedModel.name || selectedModel.model_id));
    if (selectedModel.name && selectedModel.name !== selectedModel.model_id) {
      details.append(modelElement('p', '', selectedModel.model_id));
    }
    if (selectedModel.version_name) {
      details.append(modelElement('p', 'model-picked-version', selectedModel.version_name));
    }
    picked.append(details);
    summary.append(picked);
  }

  function renderModelCards(models) {
    const grid = $('model_grid');
    grid.replaceChildren();
    for (const model of models) {
      if (selectedModel?.model_id === model.model_id) selectedModel = model;
      const card = modelElement('button', 'model-card');
      card.type = 'button';
      card.title = model.model_id;
      card.disabled = browsingLoras && loraIsListed(model.model_id);
      card.setAttribute('aria-pressed', String(selectedModel?.model_id === model.model_id));
      addModelCover(card, model);
      const tags = modelElement('span', 'model-card-top');
      tags.append(modelElement('span', 'model-card-tag', browsingLoras ? 'LoRA' : 'Checkpoint'));
      if (model.version_name) tags.append(modelElement('span', 'model-card-tag', model.version_name));
      if (card.disabled) tags.append(modelElement('span', 'model-card-tag', '已在白名单'));
      const text = modelElement('span', 'model-card-text');
      text.append(
        modelElement('span', 'model-card-name', model.name),
        modelElement('span', 'model-card-id', model.model_id),
      );
      card.append(tags, text);
      card.addEventListener('click', () => {
        grid.querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed', 'false');
        card.setAttribute('aria-pressed', 'true');
        selectedModel = model;
        renderModelSelection();
      });
      grid.append(card);
    }
    renderModelSelection();
  }

  function renderModelVersions() {
    const select = $('model_version');
    const selected = select.value;
    const groups = new Map();
    const options = new Set();
    select.replaceChildren(new Option('全部版本', ''));
    for (const item of [...modelVersions, ...discoveredVersions.values()]) {
      if (!item.version || options.has(item.version)) continue;
      options.add(item.version);
      const label = item.family_name || item.version_name;
      if (!groups.has(label)) {
        const group = document.createElement('optgroup');
        group.label = label;
        groups.set(label, group);
        select.append(group);
      }
      groups.get(label).append(new Option(item.version_name, item.version));
    }
    select.value = options.has(selected) ? selected : '';
  }

  async function loadModelVersions() {
    if (modelVersions.length) return;
    try {
      const data = unwrap(await bridge.apiGet('page/models/versions', {}));
      modelVersions = data.versions || [];
      renderModelVersions();
    } catch (_) {
      // 版本接口不可用时仍可按已浏览的模型版本筛选。
    }
  }

  async function loadModelPage(page) {
    const request = ++catalogRequest;
    const isCurrent = () => request === catalogRequest && $('model_picker').open;
    catalogPage = page;
    $('model_page').textContent = '第 ' + page + ' 页';
    $('model_prev').disabled = true;
    $('model_next').disabled = true;
    $('model_results').scrollTop = 0;
    $('model_grid').replaceChildren();
    setMeta('model_status', browsingLoras ? '正在加载 LoRA…' : '正在加载模型…');
    try {
      const route = browsingLoras ? 'page/loras/search' : 'page/models';
      const params = { query: catalogQuery, page };
      if (browsingLoras) params.model = currentModel;
      else params.version = $('model_version').value;
      const data = unwrap(await bridge.apiPost(route, params));
      if (!isCurrent()) return;
      const models = data.items || [];
      if (browsingLoras) {
        if (data.scope.model_id !== currentModel) {
          selectedModel = catalogScope = null;
          $('model_confirm').disabled = true;
          throw new Error('绘图模型已更改，请刷新页面后重试。');
        }
        catalogScope = data.scope;
        const labels = [catalogScope.model_id, catalogScope.family_name, catalogScope.version_name];
        $('model_scope').textContent = '跟随绘图模型 ' + [...new Set(labels.filter(Boolean))].join(' · ');
      } else {
        for (const model of models) {
          if (model.version) discoveredVersions.set(model.version, model);
        }
        renderModelVersions();
      }
      renderModelCards(models);
      $('model_next').disabled = !data.has_more;
      const type = browsingLoras ? '同系列 LoRA' : '文生图模型';
      const empty = data.has_more ? '本页没有匹配的' + type + '，可继续翻页。' : '没有匹配的' + type + '。';
      setMeta('model_status', models.length ? '' : empty);
    } catch (e) {
      if (isCurrent()) setMeta('model_status', e.message, 'err');
    } finally {
      if (isCurrent()) $('model_prev').disabled = page <= 1;
    }
  }

  function openModelPicker(isLora) {
    browsingLoras = isLora;
    catalogScope = null;
    const identifier = $('c_model').value.trim();
    selectedModel = !isLora && identifier ? { model_id: identifier } : null;
    $('model_title').textContent = isLora ? '选择 LoRA' : '选择绘图模型';
    $('model_type').textContent = isLora ? 'LoRA' : 'Checkpoint';
    $('model_version').hidden = isLora;
    $('model_scope').hidden = !isLora;
    $('model_scope').textContent = isLora && currentModel ? '跟随绘图模型 ' + currentModel : '';
    $('model_help').textContent = !isLora ? '完成后，还需在配置页保存。'
      : loraEntries.length >= loraMaxEntries ? '白名单已满，最多 ' + loraMaxEntries + ' 条。'
      : '完成后加入列表，再保存白名单。';
    catalogQuery = '';
    $('model_query').value = '';
    $('model_version').value = '';
    renderModelSelection();
    $('model_picker').showModal();
    if (!isLora) loadModelVersions();
    loadModelPage(1);
  }

  function renderSizeChips() {
    const box = $('size_chips');
    box.innerHTML = '';
    sizePresets.forEach((p) => {
      const b = document.createElement('button');
      b.type = 'button';
      const selected = ($('size').value || $('size').placeholder) === p.value;
      b.className = 'chip' + (selected ? ' on' : '');
      b.setAttribute('aria-pressed', String(selected));
      b.textContent = p.label + ' · ' + p.value.replace('x', '×');
      b.onclick = () => {
        $('size').value = p.value;
        renderSizeChips();
        saveWorkbenchDraft();
      };
      box.appendChild(b);
    });
  }

  // ── 配置 ────────────────────────────────────────────
  function syncProviderSelect() {
    const select = $('provider_default');
    select.replaceChildren(...providerRows.map((row) => {
      const option = document.createElement('option');
      option.value = row.id;
      option.textContent = row.name || '未命名接口';
      return option;
    }));
    select.value = defaultProvider;
  }

  function bindProviderModels(fields, profile) {
    const fetch = fields.querySelector('[data-fetch-models]');
    const more = fields.querySelector('[data-more-models]');
    const results = fields.querySelector('[data-model-results]');
    const select = fields.querySelector('[data-model-options]');
    const status = fields.querySelector('[data-model-status]');
    const input = fields.querySelector('[data-field="model"]');
    const models = new Map();
    let request = 0;
    let nextPage = '';

    function report(message, error = false) {
      status.textContent = message;
      status.hidden = !message;
      status.classList.toggle('err', error);
    }

    function showCapabilities() {
      if (profile.protocol !== 'imagifly' || !models.size) return;
      const model = models.get(input.value);
      const hints = [];
      if (model?.tiers?.length) hints.push('分辨率 ' + model.tiers.join(' / '));
      if (model?.supports_steps === false) hints.push('不支持设置步数');
      if (model?.reference_limit != null) hints.push(model.reference_limit
        ? '最多 ' + Math.min(referenceLimit, model.reference_limit) + ' 张参考图'
        : '上传参考图时平台可能自动切换模型');
      report(hints.join(' · '));
    }

    function reset() {
      request += 1;
      nextPage = '';
      models.clear();
      select.replaceChildren();
      results.hidden = true;
      more.hidden = true;
      more.disabled = false;
      fetch.hidden = profile.models_path === 'manual';
      fetch.disabled = false;
      report('');
    }

    async function load(pageToken) {
      if (!profile.api_url.trim()) {
        report('请先填写 API 基础地址。', true);
        return;
      }
      if (!pageToken) reset();
      const sequence = ++request;
      fetch.disabled = more.disabled = true;
      report('正在获取模型…');
      try {
        const data = unwrap(await bridge.apiPost('page/providers/models', {
          id: profile.id,
          api_url: profile.api_url.trim(),
          protocol: profile.protocol,
          models_path: profile.models_path,
          api_key: profile.api_key.trim(),
          page_token: pageToken,
        }));
        if (sequence !== request || !fields.isConnected) return;
        for (const item of data.items) models.set(item.id, item);
        const placeholder = new Option('请选择模型', '');
        placeholder.disabled = true;
        select.replaceChildren(placeholder, ...Array.from(models).sort(
          ([left], [right]) => left.localeCompare(right),
        ).map(([id, { label }]) => new Option(label && label !== id ? label + ' · ' + id : id, id)));
        select.value = models.has(input.value) ? input.value : '';
        nextPage = data.next_page_token === pageToken ? '' : data.next_page_token;
        results.hidden = models.size === 0;
        more.hidden = !nextPage;
        report(models.size ? '' : '暂无模型，可手动填写模型 ID。');
        showCapabilities();
      } catch (error) {
        if (sequence === request) report(error.message || '获取模型失败，可手动填写模型 ID。', true);
      } finally {
        if (sequence === request) fetch.disabled = more.disabled = false;
      }
    }

    fetch.addEventListener('click', () => load(''));
    more.addEventListener('click', () => load(nextPage));
    select.addEventListener('change', () => {
      input.value = profile.model = select.value;
      showCapabilities();
    });
    input.addEventListener('input', () => {
      select.value = models.has(input.value) ? input.value : '';
      showCapabilities();
    });
    reset();
    return reset;
  }

  function bindConfigDisclosure(toggle, content, onToggle) {
    toggle.addEventListener('click', () => {
      const expanded = content.hidden;
      toggle.setAttribute('aria-expanded', String(expanded));
      content.hidden = !expanded;
      onToggle?.(expanded);
    });
  }

  function renderProviders() {
    syncProviderSelect();
    const rows = providerRows.map((profile, index) => {
      const row = $('provider_template').content.firstElementChild.cloneNode(true);
      const legacy = profile.id === 'modelscope';
      const name = row.querySelector('[data-provider-name]');
      const toggle = row.querySelector('[data-provider-toggle]');
      const title = legacy ? name : toggle;
      const setTitle = () => { title.textContent = profile.name || '未命名接口'; };
      setTitle();
      const fields = row.querySelector('[data-provider-fields]');
      fields.hidden = legacy || collapsedProviders.has(profile.id);
      if (!legacy) {
        fields.id = 'provider-fields-' + profile.id;
        toggle.setAttribute('aria-controls', fields.id);
        toggle.setAttribute('aria-expanded', String(!fields.hidden));
        bindConfigDisclosure(toggle, fields, (expanded) => {
          if (expanded) collapsedProviders.delete(profile.id);
          else collapsedProviders.add(profile.id);
        });
        const modelsPath = fields.querySelector('[data-field="models_path"]');
        const suggestedPath = (protocol) => protocol === 'imagifly' ? imagiflyModels
          : protocol === 'gemini' ? '/v1beta/models' : '/v1/models';
        profile.models_path ||= suggestedPath(profile.protocol);
        const resetModels = bindProviderModels(fields, profile);
        const protocol = fields.querySelector('[data-field="protocol"]');
        for (const [id, label] of Object.entries(providerProtocols)) {
          const option = document.createElement('option');
          option.value = id;
          option.textContent = label;
          protocol.appendChild(option);
        }
        const size = fields.querySelector('[data-field="size"]');
        addApiOptions(fields, profile.protocol === 'imagifly');
        const syncFields = () => {
          const chat = profile.protocol === 'chat_completions';
          const gemini = profile.protocol === 'gemini';
          const imagifly = profile.protocol === 'imagifly';
          for (const field of fields.querySelectorAll('[data-imagifly]')) field.hidden = !imagifly;
          for (const option of modelsPath.options) {
            option.hidden = option.value !== 'manual' && (option.value === imagiflyModels) !== imagifly;
            option.disabled = option.hidden;
          }
          fields.querySelector('[data-size-field]').hidden = chat;
          fields.querySelector('[data-aspect-field]').hidden = chat;
          fields.querySelector('[data-quality-field]').hidden = chat || gemini;
          fields.querySelector('[data-image-model]').hidden = profile.protocol !== 'responses';
          fields.querySelector('[data-size-label]').textContent = imagifly ? '默认分辨率档位（可选）' : '默认尺寸（可选）';
          size.placeholder = imagifly ? '1k / 2k' : gemini ? '1K / 2K / 4K' : '1024x1024 / auto';
          if (imagifly) size.setAttribute('list', 'imagifly_tiers');
          else size.removeAttribute('list');
        };
        for (const input of fields.querySelectorAll('[data-field]')) {
          const key = input.dataset.field;
          input.value = profile[key] || '';
          if (key === 'api_key') input.placeholder = profile.saved ? '已配置，留空不改' : '请输入 API Key';
          if (key === 'timeout_seconds') input.placeholder = String(defaultTimeoutSeconds);
          input.addEventListener('input', () => {
            const previous = profile[key];
            profile[key] = input.value;
            if (key === 'name') { setTitle(); syncProviderSelect(); }
            if (key === 'protocol') {
              const imagifly = profile.protocol === 'imagifly';
              if (profile.models_path === suggestedPath(previous) || (imagifly && profile.models_path !== 'manual')) {
                modelsPath.value = profile.models_path = suggestedPath(profile.protocol);
              }
              if (imagifly && !profile.api_url.trim()) {
                fields.querySelector('[data-field="api_url"]').value = profile.api_url = imagiflyUrl;
              }
              addApiOptions(fields, imagifly);
              for (const field of ['size', 'aspect', 'quality', 'steps', 'negative_prompt']) {
                fields.querySelector('[data-field="' + field + '"]').value = profile[field] = '';
              }
              syncFields();
            }
            if (['api_url', 'api_key', 'protocol', 'models_path'].includes(key)) resetModels();
          });
        }
        syncFields();
      }
      for (const button of row.querySelectorAll('[data-move]')) {
        const target = index + Number(button.dataset.move);
        button.disabled = target < 0 || target >= providerRows.length;
        button.addEventListener('click', () => {
          [providerRows[index], providerRows[target]] = [providerRows[target], providerRows[index]];
          renderProviders();
        });
      }
      const remove = row.querySelector('[data-remove]');
      remove.hidden = legacy;
      remove.addEventListener('click', () => {
        collapsedProviders.delete(profile.id);
        providerRows.splice(index, 1);
        if (defaultProvider === profile.id) defaultProvider = 'modelscope';
        renderProviders();
      });
      return row;
    });
    $('provider_list').replaceChildren(...rows);
    $('provider_add').disabled = providerRows.length > providerLimit;
  }

  function addProvider() {
    const id = 'provider-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
    providerRows.push({ id, name: '新接口', protocol: 'images', api_url: '', model: '', api_key: '', size: '', image_model: '' });
    renderProviders();
  }

  function addApiOptions(root, imagifly) {
    root.querySelector('[data-aspect-options]').replaceChildren(
      new Option('使用接口默认值', ''), ...(imagifly ? ['Auto', ...ratios] : ratios).map((ratio) => new Option(ratio, ratio)),
    );
    root.querySelector('[data-quality-options]').replaceChildren(
      new Option('使用接口默认值', ''),
      ...Object.entries(imagifly ? imagiflyQualityLabels : qualityLabels).map(([value, label]) => new Option(label, value)),
    );
  }

  const modelFields = {
    model: 'c_model', model_note: 'c_model_note', size: 'c_size',
    steps_range: 'c_steps_range', size_range: 'c_size_range', guidance_range: 'c_guidance_range',
    model_preset: 'c_preset', default_negative_prompt: 'c_negative',
  };
  let modelRows = [];
  let editingModel = 0;
  let savedModels = new Map();
  let defaultModel = '';
  let loraRequest = 0;
  const loraDrafts = new Map();

  function readModelEditor() {
    const row = modelRows[editingModel];
    if (!row) return;
    for (const [key, id] of Object.entries(modelFields)) row[key] = $(id).value.trim();
  }

  function renderModelEditor(index) {
    editingModel = index;
    $('ms_status').classList.remove('meta', 'err');
    $('ms_edit').innerHTML = modelRows.map((row, i) =>
      '<option value="' + i + '">' + (i === 0 ? '默认 · ' : '') +
      escapeHtml(row.model || '待填写模型 ID') + '</option>').join('');
    $('ms_edit').value = String(index);
    $('ms_edit').disabled = $('ms_add').disabled = false;
    $('ms_remove').disabled = modelRows.length === 1;
    $('ms_default').disabled = index === 0;
    $('ms_status').textContent = '共 ' + modelRows.length + ' 个模型 · 默认使用 ' + (modelRows[0].model || '待填写');
    for (const [key, id] of Object.entries(modelFields)) $(id).value = modelRows[index][key] || '';
  }

  function focusEmptyModel() {
    const index = modelRows.findIndex(row => !row.model);
    if (index < 0) return false;
    if ($('modelscope_config').hidden) $('modelscope_toggle').click();
    renderModelEditor(index);
    const label = index === 0 ? '默认魔搭模型' : '第 ' + (index + 1) + ' 个魔搭模型';
    const action = modelRows.length > 1 ? '，或移除该项' : '';
    $('ms_status').textContent = label + ' ID 为空，请填写「作者/名称」' + action + '。';
    $('ms_status').classList.add('meta', 'err');
    $('c_model').focus();
    return true;
  }

  function bindModelEditor() {
    $('ms_edit').addEventListener('change', () => {
      readModelEditor();
      renderModelEditor(Number($('ms_edit').value));
    });
    $('c_model').addEventListener('change', () => {
      readModelEditor();
      renderModelEditor(editingModel);
    });
    $('ms_add').addEventListener('click', () => {
      readModelEditor();
      if (focusEmptyModel()) return;
      modelRows.push({ size: '1024x1024', steps_range: '1-50', size_range: '64-2048', guidance_range: '1-20' });
      renderModelEditor(modelRows.length - 1);
      $('c_model').focus();
    });
    $('ms_default').addEventListener('click', () => {
      readModelEditor();
      modelRows.unshift(...modelRows.splice(editingModel, 1));
      renderModelEditor(0);
    });
    $('ms_remove').addEventListener('click', () => {
      if (modelRows.length <= 1) return;
      modelRows.splice(editingModel, 1);
      renderModelEditor(Math.min(editingModel, modelRows.length - 1));
      $('ms_status').textContent = '保存配置后移除，已有 LoRA 白名单保留。默认模型为 ' + modelRows[0].model;
    });
    for (const id of ['test_model', 'lora_model']) {
      $(id).addEventListener('change', async () => {
        await selectModel($(id).value);
        saveWorkbenchDraft();
      });
    }
  }

  function applyModelSettings(eff) {
    if (Array.isArray(eff.step_range) && eff.step_range.length === 2) {
      stepMin = eff.step_range[0];
      stepMax = eff.step_range[1];
    }
    $('steps').min = stepMin;
    $('steps').max = stepMax;
    $('steps_hint').textContent = '（' + stepMin + '~' + stepMax + '）';

    if (Array.isArray(eff.guidance_range) && eff.guidance_range.length === 2) {
      guidMin = eff.guidance_range[0];
      guidMax = eff.guidance_range[1];
    }
    $('guidance').min = guidMin;
    $('guidance').max = guidMax;
    $('guidance_hint').textContent = '（' + guidMin + '~' + guidMax + '）';

    const defaultSize = eff.preset_size || eff.default_size || '832x1216';
    $('size').placeholder = defaultSize;
    sizePresets = eff.size_presets || [];
    const sizeRange = Array.isArray(eff.size_range) ? ' · 单边 ' + eff.size_range.join('–') + ' px' : '';
    $('size_hint').textContent = '留空使用配置尺寸 ' + defaultSize + sizeRange;
    $('steps').placeholder = eff.preset_steps ?? 8;
    $('guidance').placeholder = eff.preset_guidance ?? 1;
    $('negative').placeholder = eff.negative_prompt || '留空使用配置中的默认负向提示词';
    renderSizeChips();
    syncParameterSliders();
  }

  async function selectModel(model) {
    if (!savedModels.has(model)) return;
    const changed = currentModel !== model;
    if (changed && currentModel) {
      if (savedModels.has(currentModel) && JSON.stringify(loraEntries) !== JSON.stringify(savedLoraEntries)) {
        loraDrafts.set(currentModel, loraEntries);
      }
      for (const id of ['size', 'steps', 'guidance']) $(id).value = '';
    }
    const row = savedModels.get(model);
    $('lora_model').value = $('test_model').value = model;
    $('test_model_note').textContent = row.model_note;
    applyModelSettings(row.effective);
    if (changed || $('lora_save').disabled) await loadLoras(model);
  }

  async function loadConfig() {
    try {
      const c = unwrap(await bridge.apiGet('page/config', {}));
      $('c_api_url').value = c.api_url || '';
      $('c_api_key').value = '';
      $('c_api_key').placeholder = c.has_key
        ? ('已配置 ' + (c.api_key_masked || '') + '，留空不改')
        : '还没配置，请填写';
      const previous = modelRows[editingModel]?.model;
      const previousDefault = defaultModel;
      defaultModel = c.model;
      modelRows = [c, ...(c.modelscope_models || [])].map(row =>
        Object.fromEntries(Object.keys(modelFields).map(key => [key, row[key] || ''])));
      renderModelEditor(Math.max(0, modelRows.findIndex(row => row.model === previous)));
      savedModels = new Map(modelRows.map(row => [row.model, {
        model_note: row.model_note, effective: c.model_settings?.[row.model] || c.effective || {},
      }]));
      for (const key of loraDrafts.keys()) if (!savedModels.has(key)) loraDrafts.delete(key);
      const choices = modelRows.map(({model}, i) => '<option value="' + escapeHtml(model) + '">' +
        (i === 0 ? '默认 · ' : '') + escapeHtml(model) + '</option>').join('');
      for (const id of ['test_model', 'lora_model']) {
        $(id).innerHTML = choices;
        $(id).disabled = !workbenchReady;
      }
      $('c_timeout').value = c.timeout_seconds ?? 280;
      defaultTimeoutSeconds = c.timeout_seconds ?? 280;
      $('c_image_limit').value = c.max_images_per_call ?? 2;
      $('c_image_limit').max = c.max_images_limit ?? 10;
      referenceLimit = c.reference_image_limit ?? 4;
      referenceMaxBytes = c.reference_image_max_bytes ?? 20 * 1024 * 1024;
      imagiflyUrl = c.imagifly_url || '';
      imagiflyReferenceMaxBytes = c.imagifly_reference_max_bytes ?? 10 * 1024 * 1024;
      $('c_show_params').checked = !!c.show_params;
      $('c_llm_view_images').checked = c.llm_view_images ?? true;
      $('c_llm_view_images').disabled = false;
      if (Array.isArray(c.provider_profiles)) {
        apiProviders = c.provider_profiles;
        syncApiProviders(c.default_provider);
        providerProtocols = c.provider_protocols || {};
        providerLimit = c.provider_limit || 8;
        providerRows = c.provider_profiles.map((profile) => ({ ...profile, saved: true, api_key: '' }));
        providerRows.splice(c.modelscope_position ?? providerRows.length, 0, { id: 'modelscope', name: '魔搭社区' });
        defaultProvider = c.default_provider || 'modelscope';
        renderProviders();
        $('provider_default').disabled = false;
      }
      const keep = currentModel !== previousDefault && savedModels.has(currentModel);
      await selectModel(keep ? currentModel : defaultModel);
      $('save').disabled = false;
    } catch (e) {
      setMeta('cfg_meta', '读配置失败：' + e.message, 'err');
    }
  }

  async function saveConfig() {
    const btn = $('save');
    btn.disabled = true;
    setMeta('cfg_meta', '保存中…');
    try {
      readModelEditor();
      if (focusEmptyModel()) {
        setMeta('cfg_meta', '保存失败：' + $('ms_status').textContent, 'err');
        return;
      }
      const body = {
        api_url: $('c_api_url').value.trim(),
        ...modelRows[0],
        modelscope_models: modelRows.slice(1),
        timeout_seconds: Number($('c_timeout').value),
        max_images_per_call: Number($('c_image_limit').value),
        show_params: $('c_show_params').checked,
        llm_view_images: $('c_llm_view_images').checked,
      };
      const key = $('c_api_key').value.trim();
      if (key) body.api_key = key;
      if (providerRows.length) {
        body.provider_profiles = providerRows.filter((row) => row.id !== 'modelscope').map(({ saved, ...row }) => row);
        body.default_provider = defaultProvider;
        body.modelscope_position = providerRows.findIndex((row) => row.id === 'modelscope');
      }

      unwrap(await bridge.apiPost('page/config', body));
      setMeta('cfg_meta', '已保存配置，' + modelRows.length + ' 个魔搭模型可用。', 'ok');
      await loadConfig();
    } catch (e) {
      setMeta('cfg_meta', '保存失败：' + e.message, 'err');
    } finally {
      btn.disabled = false;
    }
  }


  // ── LoRA 管理 ────────────────────────────────────────
  let loraEntries = [];
  let savedLoraEntries = [];
  let loraMaxEntries = 10;

  const LORA_MIN_WEIGHT = 0.4;
  const LORA_MAX_WEIGHT = 1;
  const LORA_DEFAULT_WEIGHT = 1;

  function clampLoraWeight(value, fallback = LORA_DEFAULT_WEIGHT) {
    if (value === '' || value == null) return fallback;
    const num = Number(value);
    if (!Number.isFinite(num)) return fallback;
    return Math.round(Math.min(LORA_MAX_WEIGHT, Math.max(LORA_MIN_WEIGHT, num)) * 10000) / 10000;
  }

  function defaultLoraWeight(alias) {
    const entry = savedLoraEntries.find((item) => item.alias === alias);
    return clampLoraWeight(entry?.default_weight ?? LORA_DEFAULT_WEIGHT);
  }

  function formatLoraWeights(ids, weights) {
    if (!Array.isArray(ids) || !ids.length) return '';
    return ids.map((id) => (weights && weights[id] != null ? `${id}(${weights[id]})` : id)).join(' + ');
  }

  function setLoraEntries(entries) {
    savedLoraEntries = (entries || []).filter((entry) => entry.base_model === currentModel);
    loraEntries = savedLoraEntries.map((entry) => ({ ...entry }));
    renderLoras();
    renderTestLoraChips();
  }

  function loraIsListed(identifier) {
    const id = identifier.toLowerCase();
    return loraEntries.some((entry) => String(entry.model_id || '').trim().toLowerCase() === id);
  }

  function setLoraMeta(msg, kind) {
    const el = $('lora_meta');
    el.textContent = msg;
    el.className = 'meta' + (kind ? ' ' + kind : '');
  }

  async function loadLoras(model) {
    const request = ++loraRequest;
    currentModel = model;
    selectedTestLoras = [];
    selectedTestLoraWeights = {};
    setLoraEntries([]);
    for (const id of ['lora_id', 'lora_alias', 'lora_note']) $(id).value = '';
    $('lora_weight').value = '1.0';
    $('lora_save').disabled = $('lora_add').disabled = $('lora_search').disabled = true;
    setLoraMeta('正在读取当前模型的白名单…');
    try {
      const d = unwrap(await bridge.apiGet('page/loras', { model }));
      if (request !== loraRequest) return;
      if (d.model !== model) throw new Error('绘图模型已更改，请刷新页面。');
      loraMaxEntries = d.max_entries || loraMaxEntries;
      setLoraEntries(d.entries);
      if (loraDrafts.has(model)) {
        loraEntries = loraDrafts.get(model);
        loraDrafts.delete(model);
        renderLoras();
      }
      $('lora_save').disabled = $('lora_add').disabled = $('lora_search').disabled = false;
      setLoraMeta(
        (JSON.stringify(loraEntries) !== JSON.stringify(savedLoraEntries) ? '有未保存的修改 · ' : '') +
        '单次最多叠加 ' + d.max_per_call + ' 个｜每个模型最多保存 ' + loraMaxEntries + ' 条',
        ''
      );
    } catch (e) {
      if (request === loraRequest) setLoraMeta('读取失败：' + e.message, 'err');
    }
  }

  function renderLoras() {
    const box = $('lora_list');
    if (!loraEntries.length) {
      box.innerHTML = '<div class="hint-inline">白名单为空，当前没有可用的 LoRA。</div>';
      return;
    }
    box.innerHTML = loraEntries.map((e) => `
      <div class="lora-row">
        <input type="checkbox" ${e.enabled !== false ? 'checked' : ''} data-field="enabled" title="启用/停用">
        <input class="lora-f" value="${escapeHtml(e.alias || '')}" data-field="alias" title="风格短名">
        <input class="lora-f lora-id" value="${escapeHtml(e.model_id || '')}" data-field="model_id" title="Model-Id">
        <input type="number" class="lora-f-num" step="0.05" min="0.4" max="1" value="${escapeHtml(String(clampLoraWeight(e.default_weight ?? LORA_DEFAULT_WEIGHT)))}" data-field="default_weight" title="默认权重（0.4~1.0，低于 0.4 按 0.4 计）">
        <input class="lora-f" value="${escapeHtml(e.note || '')}" data-field="note" placeholder="备注">
        <button type="button" class="ghost">删</button>
      </div>`).join('');

    box.querySelectorAll('.lora-row').forEach((row, index) => {
      const entry = loraEntries[index];
      for (const input of row.querySelectorAll('[data-field]')) {
        input.addEventListener('change', () => {
          let value = input.value;
          if (input.type === 'checkbox') value = input.checked;
          else if (input.type === 'number') value = input.value.trim() === '' ? null : Number(value);
          entry[input.dataset.field] = value;
        });
      }
      row.querySelector('button').addEventListener('click', () => {
        loraEntries.splice(index, 1);
        renderLoras();
      });
    });
  }

  // 试画区的 LoRA 选择：只给「启用 + 匹配当前模型」的白名单条目，
  // 和实际出图时 select_loras() 的筛选逻辑保持一致，避免选了也不生效。
  function renderTestLoraChips() {
    const box = $('test_lora_chips');
    const hint = $('test_lora_hint');
    const usable = savedLoraEntries.filter((e) => e.enabled !== false && e.base_model === currentModel);
    selectedTestLoras = selectedTestLoras.filter((a) => usable.some((e) => e.alias === a));
    Object.keys(selectedTestLoraWeights).forEach((alias) => {
      if (!selectedTestLoras.includes(alias)) delete selectedTestLoraWeights[alias];
    });
    selectedTestLoras.forEach((alias) => {
      if (selectedTestLoraWeights[alias] == null) selectedTestLoraWeights[alias] = defaultLoraWeight(alias);
    });

    if (!usable.length) {
      box.innerHTML = '<span class="hint-inline">当前模型没有可用的 LoRA，去「LoRA 白名单」页签添加</span>';
      hint.textContent = '';
      renderTestLoraWeights();
      return;
    }
    hint.textContent = '最多选 3 个，不选则不用（已选 ' + selectedTestLoras.length + '/3）；权重 0.4~1.0（低于 0.4 按 0.4 计），多个 LoRA 出图时按比例归一化到总和 1.0';
    box.innerHTML = '';
    usable.forEach((e) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip' + (selectedTestLoras.includes(e.alias) ? ' on' : '');
      b.setAttribute('aria-pressed', String(selectedTestLoras.includes(e.alias)));
      b.textContent = e.alias;
      b.title = (e.note || e.model_id) + `（默认权重 ${defaultLoraWeight(e.alias)}）`;
      b.onclick = () => {
        const idx = selectedTestLoras.indexOf(e.alias);
        if (idx >= 0) {
          selectedTestLoras.splice(idx, 1);
          delete selectedTestLoraWeights[e.alias];
        } else if (selectedTestLoras.length >= 3) {
          setMeta('meta', '最多同时选 3 个 LoRA', 'err');
          return;
        } else {
          selectedTestLoras.push(e.alias);
          selectedTestLoraWeights[e.alias] = defaultLoraWeight(e.alias);
        }
        renderTestLoraChips();
        saveWorkbenchDraft();
      };
      box.appendChild(b);
    });
    renderTestLoraWeights();
  }

  function renderTestLoraWeights() {
    const container = $('test_lora_weights');
    if (!container) return;
    const rows = selectedTestLoras.map((alias) => {
      const entry = savedLoraEntries.find((item) => item.alias === alias);
      const defWeight = defaultLoraWeight(alias);
      const weight = clampLoraWeight(selectedTestLoraWeights[alias] ?? defWeight);
      selectedTestLoraWeights[alias] = weight;

      const row = document.createElement('div');
      row.className = 'lora-weight-row';
      row.dataset.loraWeight = alias;

      const head = document.createElement('div');
      head.className = 'lora-weight-head';
      const name = document.createElement('span');
      name.className = 'lora-weight-name';
      name.textContent = alias;
      const syncTitle = (value) => {
        name.title = entry ? `${entry.model_id}（当前权重 ${value}）` : `${alias}（当前权重 ${value}）`;
      };
      syncTitle(weight);

      const reset = document.createElement('button');
      reset.type = 'button';
      reset.className = 'ghost lora-weight-reset';
      reset.textContent = `默认 ${defWeight}`;
      reset.title = '恢复该 LoRA 在白名单中配置的默认权重';
      head.append(name, reset);

      const controls = document.createElement('div');
      controls.className = 'lora-weight-controls';
      const range = document.createElement('input');
      range.type = 'range';
      range.className = 'lora-weight-range';
      range.min = String(LORA_MIN_WEIGHT);
      range.max = String(LORA_MAX_WEIGHT);
      range.step = '0.05';
      range.value = String(weight);
      range.setAttribute('aria-label', `${alias} 权重滑块`);
      const num = document.createElement('input');
      num.type = 'number';
      num.className = 'lora-weight-number';
      num.min = String(LORA_MIN_WEIGHT);
      num.max = String(LORA_MAX_WEIGHT);
      num.step = '0.05';
      num.value = String(weight);
      num.setAttribute('aria-label', `${alias} 权重数值`);
      controls.append(range, num);

      range.addEventListener('input', () => {
        const value = clampLoraWeight(range.value, weight);
        selectedTestLoraWeights[alias] = value;
        num.value = String(value);
        syncTitle(value);
        saveWorkbenchDraft();
      });
      num.addEventListener('input', () => {
        if (num.value.trim() === '') return;
        const raw = Number(num.value);
        if (!Number.isFinite(raw) || raw < LORA_MIN_WEIGHT || raw > LORA_MAX_WEIGHT) return;
        const value = clampLoraWeight(raw, weight);
        selectedTestLoraWeights[alias] = value;
        range.value = String(value);
        syncTitle(value);
        saveWorkbenchDraft();
      });
      num.addEventListener('change', () => {
        const value = clampLoraWeight(num.value, selectedTestLoraWeights[alias] ?? defWeight);
        selectedTestLoraWeights[alias] = value;
        num.value = String(value);
        range.value = String(value);
        syncTitle(value);
        saveWorkbenchDraft();
      });
      reset.addEventListener('click', () => {
        selectedTestLoraWeights[alias] = defWeight;
        num.value = String(defWeight);
        range.value = String(defWeight);
        syncTitle(defWeight);
        saveWorkbenchDraft();
      });

      row.append(head, controls);
      return row;
    });
    container.replaceChildren(...rows);
  }

  async function saveLoras() {
    const model = currentModel;
    const request = ++loraRequest;
    $('test_model').disabled = $('lora_model').disabled = true;
    $('lora_save').disabled = $('lora_add').disabled = $('lora_search').disabled = true;
    $('lora_list').inert = true;
    try {
      const d = unwrap(await bridge.apiPost('page/loras', { model, entries: loraEntries }));
      if (request !== loraRequest) return;
      setLoraEntries(d.entries);
      saveWorkbenchDraft();
      setLoraMeta('已保存 ' + loraEntries.length + ' 条', 'ok');
    } catch (e) {
      if (request === loraRequest) setLoraMeta('保存失败：' + e.message, 'err');
    } finally {
      $('lora_list').inert = false;
      if (request === loraRequest) {
        $('test_model').disabled = $('lora_model').disabled = false;
        $('lora_save').disabled = $('lora_add').disabled = $('lora_search').disabled = false;
      }
    }
  }

  async function addLora() {
    if (loraEntries.length >= loraMaxEntries) {
      setLoraMeta('当前模型的白名单已满，最多 ' + loraMaxEntries + ' 条。', 'err');
      return;
    }
    const id = $('lora_id').value.trim();
    const alias = $('lora_alias').value.trim();
    if (!id || !alias) { setLoraMeta('Model-Id 和风格短名都要填', 'err'); return; }
    loraEntries.push({
      model_id: id,
      alias: alias,
      base_model: currentModel,
      default_weight: clampLoraWeight($('lora_weight').value || LORA_DEFAULT_WEIGHT),
      note: $('lora_note').value.trim(),
      enabled: true,
    });
    $('lora_id').value = '';
    $('lora_alias').value = '';
    $('lora_note').value = '';
    renderLoras();
    setLoraMeta('已加入列表，记得点「保存」', '');
  }

  function addCatalogLora(model, baseModel) {
    const name = Array.from(String(model.name || '').trim() || model.model_id.split('/').pop());
    const used = new Set(loraEntries.map((entry) => String(entry.alias || '').trim().toLowerCase()));
    used.add(model.model_id.toLowerCase());
    let alias = name.slice(0, 16).join('');
    for (let number = 2; used.has(alias.toLowerCase()); number++) {
      const suffix = ' ' + number;
      alias = name.slice(0, 16 - suffix.length).join('') + suffix;
    }
    loraEntries.push({
      model_id: model.model_id,
      alias,
      base_model: baseModel,
      default_weight: 1,
      note: '',
      enabled: true,
    });
    renderLoras();
    setLoraMeta('已加入列表，记得点「保存」', '');
  }

  // ── 魔搭生图 ─────────────────────────────────────────
  function updatePromptCounts() {
    for (const id of ['prompt', 'negative']) {
      const input = $(id);
      $(id + '_count').textContent = Array.from(input.value).length + ' / ' + input.maxLength;
    }
  }

  function syncParameterSliders() {
    for (const id of ['steps', 'guidance']) {
      const input = $(id);
      const slider = $(id + '_slider');
      slider.min = input.min;
      slider.max = input.max;
      slider.value = input.value || input.placeholder;
    }
  }

  function readWorkbenchDraft() {
    const draft = {
      model: currentModel,
      loras: [...selectedTestLoras],
      lora_weights: Object.fromEntries(
        selectedTestLoras.map((alias) => [alias, clampLoraWeight(selectedTestLoraWeights[alias] ?? defaultLoraWeight(alias))]),
      ),
    };
    for (const [key, id] of Object.entries(DRAFT_FIELDS)) draft[key] = $(id).value;
    return draft;
  }

  function nextDraftRevision() {
    draftRevision = Math.max(draftRevision + 1, Date.now() * 1000);
    return draftRevision;
  }

  async function saveWorkbenchDraft() {
    if (!workbenchReady) return;
    const revision = nextDraftRevision();
    try {
      unwrap(await bridge.apiPost('page/workbench', { revision, draft: readWorkbenchDraft() }));
      if (revision === draftRevision) $('draft_status').textContent = '';
    } catch (e) {
      if (revision === draftRevision) $('draft_status').textContent = '草稿保存失败，可继续编辑重试。';
    }
  }

  function renderWorkbenchResult(data) {
    lastResultId = data.id;
    const mime = data.mime || 'image/png';
    const source = 'data:' + mime + ';base64,' + data.image_b64;
    $('preview').src = source;
    $('preview').classList.remove('hidden');
    $('preview_empty').hidden = true;
    const download = $('download_image');
    const extension = mime === 'image/jpeg' ? 'jpg' : mime === 'image/webp' ? 'webp' : 'png';
    download.href = source;
    download.download = 'modelscope-' + data.id + '.' + extension;
    download.classList.remove('hidden');

    const params = data.params || {};
    const lines = [
      [params.provider, params.model].filter(Boolean).join(' · '),
      [params.size, params.steps != null ? params.steps + ' 步' : '',
        params.guidance != null ? 'CFG ' + params.guidance : '',
        params.seed != null ? 'Seed ' + params.seed : ''].filter(Boolean).join(' · '),
      formatLoraWeights(params.loras, params.lora_weights) ? 'LoRA ' + formatLoraWeights(params.loras, params.lora_weights) : '',
    ];
    $('params').textContent = lines.filter(Boolean).join('\n');
    $('params').classList.remove('hidden');
    lastResultSummary = '完成 · ' + (data.bytes / 1024).toFixed(0) + ' KB · ' +
      (data.elapsed_ms / 1000).toFixed(1) + ' 秒';
  }

  function renderWorkbenchState(data) {
    if (data.result && data.result.id !== lastResultId) renderWorkbenchResult(data.result);
    const previous = workbenchJob;
    workbenchJob = data.job;
    const running = workbenchJob?.status === 'running';
    $('go').disabled = !workbenchReady || running;
    $('go').textContent = running ? '生成中…' : '开始生图';
    clearTimeout(workbenchPoll);
    if (running) {
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - workbenchJob.started_at));
      setMeta('meta', '后台生成中 · 已等待 ' + seconds + ' 秒', 'busy');
      workbenchPoll = setTimeout(refreshWorkbench, 1500);
    } else if (workbenchJob?.status === 'failed') {
      setMeta('meta', '出图失败：' + workbenchJob.message, 'err');
    } else if (!workbenchJob && previous?.status === 'running') {
      setMeta('meta', '找不到之前的出图任务，请重新开始。', 'err');
    } else {
      setMeta('meta', lastResultSummary, lastResultSummary ? 'ok' : '');
    }
  }

  async function refreshWorkbench() {
    try {
      const data = unwrap(await bridge.apiGet('page/workbench', { result_id: lastResultId }));
      renderWorkbenchState(data);
    } catch (e) {
      setMeta('meta', '暂时无法读取出图进度，正在重试…', 'busy');
      workbenchPoll = setTimeout(refreshWorkbench, 3000);
    }
  }

  async function restoreWorkbench() {
    let data;
    try {
      data = unwrap(await bridge.apiGet('page/workbench', {}));
      draftRevision = data.revision || 0;
      const draft = data.draft || {};
      if (draft.model && savedModels.has(draft.model)) await selectModel(draft.model);
      for (const [key, id] of Object.entries(DRAFT_FIELDS)) {
        if (typeof draft[key] === 'string') $(id).value = draft[key];
      }
      selectedTestLoras = draft.model === currentModel && Array.isArray(draft.loras) ? draft.loras : [];
      selectedTestLoraWeights = {};
      selectedTestLoras.forEach((alias) => {
        selectedTestLoraWeights[alias] = clampLoraWeight(draft.lora_weights?.[alias] ?? defaultLoraWeight(alias));
      });
    } catch (e) {
      $('draft_status').textContent = '恢复工作台失败：' + e.message;
    }
    updatePromptCounts();
    syncParameterSliders();
    renderSizeChips();
    renderTestLoraChips();
    for (const id of ['prompt_fields', 'option_fields', 'lora_fields']) $(id).disabled = false;
    workbenchReady = true;
    $('test_model').disabled = $('lora_model').disabled = !savedModels.size;
    renderWorkbenchState(data || {});
  }

  async function generate() {
    if ($('go').disabled) return;
    const draft = readWorkbenchDraft();
    if (!draft.prompt.trim()) {
      setMeta('meta', '请先填写正向提示词。', 'err');
      $('prompt').focus();
      return;
    }

    $('go').disabled = true;
    $('go').textContent = '提交中…';
    setMeta('meta', '正在提交出图任务…', 'busy');
    const revision = nextDraftRevision();
    try {
      const data = unwrap(await bridge.apiPost('page/workbench', { draft, revision, workspace: 'modelscope', generate: true }));
      $('draft_status').textContent = '';
      renderWorkbenchState(data);
      if (data.job?.status === 'succeeded') await refreshWorkbench();
    } catch (e) {
      try {
        const data = unwrap(await bridge.apiGet('page/workbench', { result_id: lastResultId }));
        if (data.job?.status === 'running' || data.job?.id === revision) {
          renderWorkbenchState(data);
          return;
        }
      } catch (_) {}
      setMeta('meta', '提交失败：' + e.message, 'err');
      $('go').disabled = false;
      $('go').textContent = '开始生图';
    }
  }

  function bindWorkbenchFields() {
    for (const id of Object.values(DRAFT_FIELDS)) {
      $(id).addEventListener('input', () => {
        updatePromptCounts();
        syncParameterSliders();
        if (id === 'size') renderSizeChips();
        saveWorkbenchDraft();
      });
    }
    for (const id of ['steps', 'guidance']) {
      const slider = $(id + '_slider');
      slider.addEventListener('input', () => { $(id).value = slider.value; });
      slider.addEventListener('change', saveWorkbenchDraft);
    }
    $('random_seed').addEventListener('click', () => {
      $('seed').value = '-1';
      saveWorkbenchDraft();
    });
    $('go').addEventListener('click', generate);
    $('prompt_fields').addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        generate();
      }
    });
  }

  function syncApiProviders(preferred) {
    const select = $('api_provider');
    const before = select.value;
    select.replaceChildren(
      ...apiProviders.map((profile) => new Option(profile.name, profile.id)),
    );
    select.value = [before, preferred, apiProviders[0]?.id]
      .find((id) => apiProviders.some((profile) => profile.id === id)) || '';
    if (!apiProviders.length) select.add(new Option('请先在配置中添加 API 接口', ''));
    syncApiFields();
  }

  function currentApiProvider() {
    return apiProviders.find((profile) => profile.id === $('api_provider').value);
  }

  function apiReferenceBytes() {
    return currentApiProvider()?.protocol === 'imagifly' ? imagiflyReferenceMaxBytes : referenceMaxBytes;
  }

  function syncApiFields() {
    const provider = currentApiProvider();
    const gemini = provider?.protocol === 'gemini';
    const chat = provider?.protocol === 'chat_completions';
    const imagifly = provider?.protocol === 'imagifly';
    if (apiProtocol !== provider?.protocol) {
      apiProtocol = provider?.protocol;
      addApiOptions($('api_form'), imagifly);
      $('api_size').value = $('api_steps').value = $('api_negative').value = '';
    }
    $('api_steps_field').hidden = $('api_negative_field').hidden = !imagifly;
    $('api_steps').placeholder = provider?.steps || '正整数或 low / standard / high';
    $('api_negative').placeholder = provider?.negative_prompt || '留空使用接口默认值';
    $('api_size_label').textContent = imagifly ? '分辨率档位' : '图像大小';
    $('api_reference_limit').textContent =
      `最多 ${referenceLimit} 张，每张不超过 ${apiReferenceBytes() / 1024 / 1024} MiB。`
      + (imagifly ? '具体数量受模型限制，平台可能自动切换模型。' : '');
    $('api_model').textContent = provider?.model || '';
    $('api_fields').disabled = !apiWorkbenchReady || !provider;
    $('api_go').disabled = !apiWorkbenchReady || !provider || apiRunning;
    $('api_force_fetch').disabled = !apiWorkbenchReady || apiSubmitting || apiFetching;
    $('api_size_field').hidden = !provider || chat;
    $('api_aspect_field').hidden = !provider || chat;
    $('api_quality_field').hidden = !provider || chat || gemini;
    $('api_size').placeholder = provider?.size || '使用接口默认值';
    $('api_timeout').placeholder = String(provider?.timeout_seconds ?? defaultTimeoutSeconds);
    const useReferences = $('api_operation').value !== 'generate';
    $('api_reference_fields').hidden = !useReferences;
    $('api_go').textContent = apiRunning ? '生成中…' : $('api_operation').value === 'edit' ? '修改图片' : '开始生图';
    $('api_edit_result').disabled = !provider || apiRunning;
    const sizes = imagifly ? ['1k', '2k'] : gemini ? ['1K', '2K', '4K'] : ['auto', '1024x1024', '1024x1536', '1536x1024'];
    $('api_sizes').replaceChildren(...sizes.map((size) => new Option(size, size)));
    $('api_options_hint').textContent = !provider || chat ? '' : imagifly
      ? '分辨率和步数取决于模型。步数可填正整数、low、standard 或 high。留空使用接口默认值。'
      : gemini
      ? '尺寸档位和宽高比取决于所选 Gemini 模型。'
      : '填写尺寸时优先使用该尺寸。只选宽高比时按模型支持的尺寸生成。';
  }

  function removeApiReference(item) {
    if (item.file) URL.revokeObjectURL(item.preview);
    apiReferences = apiReferences.filter((reference) => reference !== item);
    renderApiReferences();
  }

  function addApiReference(reference) {
    if (reference.id && apiReferences.some((item) => item.id === reference.id)) return true;
    if (apiReferences.length >= referenceLimit) return false;
    apiReferences.push(reference);
    renderApiReferences();
    return true;
  }

  function renderApiReferences() {
    $('api_references').replaceChildren(...apiReferences.map((item) => {
      const row = document.createElement('li');
      const thumbnail = document.createElement('img');
      thumbnail.src = item.preview;
      thumbnail.alt = '';
      const label = document.createElement('span');
      label.textContent = item.name;
      label.title = item.name;
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'ghost';
      remove.textContent = '移除';
      remove.setAttribute('aria-label', '移除 ' + item.name);
      remove.addEventListener('click', () => removeApiReference(item));
      row.append(thumbnail, label, remove);
      return row;
    }));
  }

  function loadApiReferenceFiles() {
    const input = $('api_reference_upload');
    const files = [...input.files];
    input.value = '';
    setMeta('api_reference_status', '', '');
    if (files.length + apiReferences.length > referenceLimit) {
      setMeta('api_reference_status', `最多使用 ${referenceLimit} 张参考图。`, 'err');
      return;
    }
    for (const file of files) {
      if (file.size > apiReferenceBytes() || !['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
        setMeta('api_reference_status', '请上传大小符合要求的 PNG、JPEG 或 WebP 图片。', 'err');
        return;
      }
    }
    for (const file of files) addApiReference({ type: 'upload', file, name: file.name, preview: URL.createObjectURL(file) });
  }

  function readApiReference(item) {
    if (item.type === 'history') return { type: 'history', id: item.id };
    if (!item.file) return { type: 'upload', data: item.data };
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve({ type: 'upload', data: reader.result.split(',')[1] });
      reader.onerror = () => reject(new Error('读取参考图失败，请重新选择文件。'));
      reader.readAsDataURL(item.file);
    });
  }

  async function saveApiWorkbench(generate = false) {
    if (!apiWorkbenchReady || (generate && (apiRunning || !$('api_provider').value))) return;
    const draft = Object.fromEntries(Object.entries(apiDraftFields).map(([key, id]) => [key, $(id).value]));
    if (currentApiProvider()?.protocol !== 'imagifly') {
      delete draft.steps;
      delete draft.negative_prompt;
    }
    if (generate && !draft.prompt.trim()) return;
    const references = draft.operation === 'generate' ? [] : [...apiReferences];
    if (generate && draft.operation !== 'generate' && !references.length) {
      setMeta('api_reference_status', '请添加至少一张参考图。', 'err');
      return;
    }
    apiRevision = Math.max(apiRevision + 1, Date.now() * 1000);
    if (generate) {
      clearTimeout(apiPoll);
      apiStatusRequest += 1;
      apiFetching = false;
      apiSubmitting = true;
      apiRunning = true;
      syncApiFields();
      setMeta('api_status', '正在提交出图任务…', 'busy');
    }
    try {
      const data = unwrap(await bridge.apiPost('page/workbench', {
        workspace: 'api', revision: apiRevision, draft, generate,
        ...(generate && references.length ? { references: await Promise.all(references.map(readApiReference)) } : {}),
      }));
      setMeta('api_draft_status', '', '');
      if (generate) {
        apiSubmitting = false;
        renderApiWorkbench(data);
      }
    } catch (error) {
      if (generate) {
        apiSubmitting = false;
        setMeta('api_status', error.message || 'API 出图提交失败。', 'err');
        // 请求可能已到达服务器，先恢复任务状态，避免重复提交。
        await refreshApiWorkbench();
      } else {
        setMeta('api_draft_status', '草稿保存失败，可继续编辑重试。', 'err');
      }
    }
  }

  function renderApiWorkbench(data, forced = false) {
    if (data.result && (forced || apiResultId !== data.result.id)) {
      const result = data.result;
      apiResultId = result.id;
      const mime = result.mime || 'image/png';
      const source = 'data:' + mime + ';base64,' + result.image_b64;
      $('api_preview').src = source;
      apiResultReference = result.archive_id
        ? { type: 'history', id: result.archive_id, preview: source, name: '当前生成结果' }
        : { type: 'upload', data: result.image_b64, preview: source, name: '当前生成结果' };
      $('api_edit_result').hidden = false;
      $('api_preview').classList.remove('hidden');
      $('api_empty').hidden = true;
      const download = $('api_download');
      download.href = source;
      const extension = { 'image/jpeg': 'jpg', 'image/webp': 'webp' }[mime] || 'png';
      download.download = 'api-image-' + result.id + '.' + extension;
      download.classList.remove('hidden');
      const params = result.params || {};
      $('api_params').textContent = [
        [params.provider, params.model].filter(Boolean).join(' · '),
        [params.size, params.requested_aspect, qualityLabel(params.quality),
          params.steps && '步数 ' + params.steps].filter(Boolean).join(' · '),
      ].filter(Boolean).join('\n');
      $('api_params').classList.remove('hidden');
      apiResultSummary = '完成 · ' + (result.bytes / 1024).toFixed(0) + ' KB · '
        + (result.elapsed_ms / 1000).toFixed(1) + ' 秒';
    }
    clearTimeout(apiPoll);
    apiRunning = data.job?.status === 'running';
    syncApiFields();
    if (apiRunning) {
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - data.job.started_at));
      const status = forced ? '已重新查询，接口仍未返回图片' : '等待 API 返回图片';
      setMeta('api_status', status + ' · 已等待 ' + seconds + ' 秒', 'busy');
      apiPoll = setTimeout(refreshApiWorkbench, 1500);
    } else if (data.job?.status === 'failed') {
      setMeta('api_status', '出图失败：' + data.job.message, 'err');
    } else if (data.job?.status === 'succeeded') {
      setMeta('api_status', apiResultSummary, 'ok');
    } else if (forced) {
      setMeta('api_status', '当前没有可获取的出图任务。', '');
    }
  }

  async function refreshApiWorkbench(forced = false) {
    clearTimeout(apiPoll);
    const sequence = ++apiStatusRequest;
    if (forced) {
      apiFetching = true;
      $('api_force_fetch').disabled = true;
      setMeta('api_status', '正在获取当前任务的结果…', 'busy');
    }
    try {
      const query = forced ? { workspace: 'api', refresh: Date.now() } : { workspace: 'api', result_id: apiResultId };
      const data = unwrap(await bridge.apiGet('page/workbench', query));
      if (sequence === apiStatusRequest) renderApiWorkbench(data, forced);
    } catch (error) {
      if (sequence !== apiStatusRequest) return;
      if (apiRunning) {
        setMeta('api_status', '暂时无法读取出图进度，正在重试…', 'busy');
        apiPoll = setTimeout(refreshApiWorkbench, 3000);
      } else {
        setMeta('api_status', error.message || '获取图片失败，请重试。', 'err');
      }
    } finally {
      if (forced && sequence === apiStatusRequest) {
        apiFetching = false;
        $('api_force_fetch').disabled = !apiWorkbenchReady || apiSubmitting;
      }
    }
  }

  async function restoreApiWorkbench() {
    if (apiWorkbenchReady || apiRestoring) return;
    apiRestoring = true;
    try {
      const data = unwrap(await bridge.apiGet('page/workbench', { workspace: 'api' }));
      apiRevision = data.revision || 0;
      const savedProvider = apiProviders.find((profile) => profile.id === data.draft?.provider_id);
      if (savedProvider) $('api_provider').value = savedProvider.id;
      syncApiFields();
      for (const [key, id] of Object.entries(apiDraftFields)) {
        if (key === 'provider_id' || (!savedProvider && key !== 'prompt')) continue;
        const value = data.draft?.[key];
        if (typeof value !== 'string') continue;
        if (key === 'operation') {
          if (!apiReferences.length && ['generate', 'reference', 'edit'].includes(value)) $(id).value = value;
        } else {
          $(id).value = value;
        }
      }
      apiWorkbenchReady = true;
      renderApiWorkbench(data);
    } catch (error) {
      apiWorkbenchReady = false;
      setMeta('api_status', '恢复 API 工作台失败：' + error.message, 'err');
    } finally {
      apiRestoring = false;
    }
  }

  function bindApiWorkbench() {
    for (const [key, id] of Object.entries(apiDraftFields)) {
      $(id).addEventListener('input', () => {
        if (key === 'provider_id') {
          $('api_size').value = $('api_aspect').value = $('api_quality').value = '';
          $('api_timeout').value = $('api_steps').value = $('api_negative').value = '';
          syncApiFields();
        }
        if (key === 'operation') syncApiFields();
        saveApiWorkbench();
      });
    }
    $('api_form').addEventListener('submit', (event) => {
      event.preventDefault();
      saveApiWorkbench(true);
    });
    $('api_reference_upload').addEventListener('change', loadApiReferenceFiles);
    $('api_force_fetch').addEventListener('click', () => refreshApiWorkbench(true));
    $('api_choose_history').addEventListener('click', () => showTab('history'));
    $('api_edit_result').addEventListener('click', () => {
      if (!apiResultReference) return;
      for (const item of apiReferences) if (item.file) URL.revokeObjectURL(item.preview);
      apiReferences = [apiResultReference];
      renderApiReferences();
      $('api_operation').value = 'edit';
      syncApiFields();
      $('api_prompt').focus();
      saveApiWorkbench();
    });
  }

  // ── 启动 ────────────────────────────────────────────
  function waitBridge(timeoutMs) {
    const pick = () => window.AstrBotPluginView || null;
    const now = pick();
    if (now) return Promise.resolve(now);
    return new Promise((resolve) => {
      const started = Date.now();
      const t = setInterval(() => {
        const found = pick();
        if (found || Date.now() - started >= timeoutMs) {
          clearInterval(t);
          resolve(found);
        }
      }, 60);
    });
  }

  async function boot() {
    renderSizeChips();

    document.querySelectorAll('.tab').forEach((t) => {
      t.addEventListener('click', () => showTab(t.dataset.tab));
    });
    let initialTab = 'test';
    try { initialTab = localStorage.getItem(TAB_STORAGE_KEY) || 'test'; } catch (_) {}
    if (!document.querySelector('.panel[data-panel="' + initialTab + '"]')) initialTab = 'test';
    showTab(initialTab);

    bindConfigDisclosure($('provider_toggle'), $('provider_config'));
    bindConfigDisclosure($('modelscope_toggle'), $('modelscope_config'));
    $('save').addEventListener('click', saveConfig);
    $('provider_add').addEventListener('click', addProvider);
    $('provider_default').addEventListener('change', () => { defaultProvider = $('provider_default').value; });
    try {
      const savedSize = Number(localStorage.getItem(historySizeKey));
      if ([10, 20, 30, 50].includes(savedSize)) historySize = savedSize;
    } catch (_) {}
    $('history_page_size').value = String(historySize);
    $('history_page_size').addEventListener('change', () => loadHistory(1, Number($('history_page_size').value)));
    $('history_all').addEventListener('change', () => {
      for (const box of $('history_grid').querySelectorAll('input')) box.checked = $('history_all').checked;
      updateHistorySelection();
    });
    $('history_delete_selected').addEventListener('click', () => confirmHistoryDeletion(selectedHistory()));
    $('history_cancel').addEventListener('click', () => $('history_confirm').close());
    $('history_confirm').addEventListener('cancel', (event) => {
      if (deletingHistory) event.preventDefault();
    });
    $('history_confirm').addEventListener('close', () => { pendingDeletion = []; });
    $('history_confirm_delete').addEventListener('click', deleteHistory);
    $('history_refresh').addEventListener('click', () => loadHistory(historyPage));
    $('history_prev').addEventListener('click', () => loadHistory(historyPage - 1));
    $('history_next').addEventListener('click', () => loadHistory(historyPage + 1));
    $('history_close').addEventListener('click', () => $('history_dialog').close());
    $('history_dialog').addEventListener('close', () => {
      if ($('history_dialog').open) return;
      $('history_image').removeAttribute('src');
      $('history_download').removeAttribute('href');
      $('history_reference').onclick = null;
      $('history_delete').onclick = null;
    });
    $('model_open').addEventListener('click', () => openModelPicker(false));
    $('lora_search').addEventListener('click', () => openModelPicker(true));
    $('model_search').addEventListener('submit', (event) => {
      event.preventDefault();
      catalogQuery = $('model_query').value.trim();
      loadModelPage(1);
    });
    $('model_version').addEventListener('change', () => {
      catalogQuery = $('model_query').value.trim();
      loadModelPage(1);
    });
    $('model_prev').addEventListener('click', () => loadModelPage(catalogPage - 1));
    $('model_next').addEventListener('click', () => loadModelPage(catalogPage + 1));
    $('model_picker').addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        $('model_picker').close();
      }
    });
    for (const id of ['model_close', 'model_cancel']) {
      $(id).addEventListener('click', () => $('model_picker').close());
    }
    $('model_confirm').addEventListener('click', () => {
      if (!selectedModel) return;
      if (browsingLoras) {
        if (!catalogScope || loraEntries.length >= loraMaxEntries || loraIsListed(selectedModel.model_id)) return;
        addCatalogLora(selectedModel, catalogScope.model_id);
      } else {
        $('c_model').value = selectedModel.model_id;
        readModelEditor();
        renderModelEditor(editingModel);
      }
      $('model_picker').close();
    });
    bindModelEditor();
    bindWorkbenchFields();
    bindApiWorkbench();
    $('lora_save').addEventListener('click', saveLoras);
    $('lora_add').addEventListener('click', addLora);

    bridge = bridge || (await waitBridge(4000));
    if (!bridge) {
      setMeta('cfg_meta', 'Bridge 未注入：请从 AstrBot 插件的「页面」入口打开本页', 'err');
      historyStatus('history_status', '请从 AstrBot 插件详情页打开工作台。', 'err');
      return;
    }
    try {
      await bridge.ready();
    } catch (error) {
      setMeta('cfg_meta', '视图初始化失败：' + (error.message || '无法连接 AstrBot'), 'err');
      historyStatus('history_status', '无法连接 AstrBot。', 'err');
      return;
    }
    bridgeReady = true;
    if (activeTab === 'history') loadHistory(historyPage);
    await loadConfig();
    if (activeTab === 'api') await restoreApiWorkbench();
    $('model_open').disabled = false;
    await restoreWorkbench();
  }

  boot();
})();
