"""Public demo smoke check. The browser, HTTP checks and interactions all run on Modal."""
import modal

app = modal.App('paysim-public-browser-check')
image = (modal.Image.debian_slim(python_version='3.13')
         .pip_install('uv==0.9.18')
         .run_commands('uv pip install --system playwright==1.55.0',
                       'python -m playwright install --with-deps chromium --only-shell'))


@app.function(image=image, cpu=1, memory=2048, timeout=360, retries=0)
def check(base: str = 'https://tonyshelby-paysim-fraud-review.hf.space'):
    from pathlib import Path
    import re
    from tempfile import TemporaryDirectory
    from playwright.sync_api import sync_playwright

    base = base.rstrip('/')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={'width': 1500, 'height': 1050})
        page = context.new_page()
        page.set_default_timeout(65000)
        page.on('pageerror', lambda e: print('PAGE ERROR', e))
        page.on('console', lambda c: print('console:', c.text[:200]) if c.type == 'error' else None)
        try:
            health = page.request.get(base+'/health')
            print('/health', health.status, health.text()[:100])
            assert health.ok and health.json()['status'] == 'ok'
            assert page.request.get(base+'/docs').ok
            info = page.request.get(base+'/model-info').json()
            print('Policy:', info['policy'])
            tx = dict(type='TRANSFER', amount=420000, step=16, dest_prior_tx_count=0, account_age='180-365d', device_status='new', failed_attempts='0', addr_mismatch='match', ip_billing_dist='same_city')
            scored = page.request.post(base+'/score', data=tx).json()
            print('Public score', scored)
            assert scored['action'] == 'MANUAL_REVIEW' and len(scored['top_reasons']) == 3
            batch = page.request.post(base+'/score_batch', data={'transactions': [tx, {'type':'PAYMENT','amount':0}]}).json()['results']
            assert len(batch) == 2 and batch[0]['action'] == scored['action']
            page.goto(base+'/', wait_until='domcontentloaded')
            page.get_by_role('link', name=re.compile('Human review')).first.click()
            page.get_by_role('button', name=re.compile('Start review session')).click()
            page.get_by_text('Why the model flagged it', exact=False).first.wait_for()
            first = page.get_by_text(re.compile('^Case #')).first.inner_text()
            page.get_by_role('button', name=re.compile('Confirm fraud')).click()
            page.get_by_text('Cases reviewed', exact=True).first.wait_for()
            second = page.get_by_text(re.compile('^Case #')).first.inner_text()
            print('Review progressed:', first, 'to', second)
            assert first != second
            page.get_by_role('link', name=re.compile('Business cost')).first.click()
            page.get_by_text('What the fraud policy saves', exact=False).first.wait_for()
            page.get_by_role('link', name=re.compile('Monitoring')).first.click()
            page.get_by_role('button', name='Generate Evidently report').wait_for()
            page.get_by_text('Config', exact=False).first.click()
            page.get_by_text('Real PaySim test split', exact=True).first.click()
            page.get_by_text(re.compile('208,896 and 89,688')).first.wait_for(timeout=105000)
            page.get_by_text(re.compile('window 721.743')).first.wait_for()
            print('PaySim monitoring loaded: full validation and test, final drift window rendered')
            page.get_by_role('button', name='Generate Evidently report').click()
            download = page.get_by_text('Download HTML report', exact=False).first
            download.wait_for(timeout=120000)
            with page.expect_download(timeout=60000) as done:
                download.click()
            report = done.value.path().read_bytes()
            print('Downloaded file:', done.value.suggested_filename, len(report), 'bytes')
            assert done.value.suggested_filename == 'drift_report.html'
            assert len(report) > 100000 and b'<script' in report.lower()
            # Playwright's temporary download has no extension; open as the user would.
            with TemporaryDirectory() as tmp:
                html = Path(tmp) / 'drift_report.html'
                done.value.save_as(html)
                preview = context.new_page()
                preview.goto(html.as_uri(), wait_until='domcontentloaded')
                preview.get_by_text(re.compile('Data Drift|Dataset Drift|Drifted Columns', re.I)).first.wait_for()
                print('Rendered HTML:', preview.locator('body').inner_text()[:240])
                preview.close()
            assert not page.locator('[data-testid="stException"]').count()
            assert 'Scoring API call failed' not in page.locator('body').inner_text()
            print('PASS: unauthenticated API, queue, cost, PaySim replay and Evidently HTML download')
        finally:
            context.close()
            browser.close()
