# curl -O 'https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-release/software/9.0.0/20260209000323836/aarch64/Ascend-cann-950-ops_9.0.0_linux-x86_64.run' \
# -H 'Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7' \
# -H 'Accept-Language: zh-CN,zh;q=0.9' \
# -H 'Connection: keep-alive' \
# -b '_frid=6f0aad268d4e4b0dab6f8769f2f78a0a; cbc-sid=2049376437f61e64e0d6ed9eb9622e545bcbf30b9417be15ffff88d4568fe414292023db487637da37aa; vk=e7306a7f-eaaa-4bbf-8949-4a8f7894d4dd; ua=c42bfff30ffd406bb3f88b243e566a19; SessionID=378281e6-3c7f-43d2-a37d-d0182f020ae6; ad_mdm=; ad_cmp=; ad_ctt=; ad_tm=; ukey_sn=; domain_tag=c42bfff30ffd406bb3f88b243e566a19; user_tag=15bb7e6d67a14011b54616fadf9d8143; masked_domain=X***203; masked_user=X***203; masked_phone=186****4574; usite=cn; popup_max_time=15; x-framework-ob=; graystatus=inGray; ad_sc=gitcodedspace; ad_adp=gitcodeEnvironment; cf=gitcodedspace; LastAdSource=gitcodedspace; ECO_CN_ID=IEz7w2_8Tr_H5GN-CJIENA.._-_1770003697_-_J_9xml2mSCN2grk_bbKierSCQq0.; csrf-eco=d6c00127-fe68-45c2-b3fd-7e6a76083f9f; _fr_ssid=d0e7bee1aca942d39fd891edf6a496a1; locale=zh-cn; ECO_CN_ID_M3=BwKAd00pzmebPR227YKsBQ.._-_1770041552_-_1JFXI2mgWZ-jzHrjNEjI6y_MWeo.' \
# -H 'Referer: https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-release/software/9.0.0/20260209000323836/aarch64/' \
# -H 'Sec-Fetch-Dest: document' \
# -H 'Sec-Fetch-Mode: navigate' \
# -H 'Sec-Fetch-Site: same-origin' \
# -H 'Sec-Fetch-User: ?1' \
# -H 'Upgrade-Insecure-Requests: 1' \
# -H 'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36' \
# -H 'sec-ch-ua: "Chromium";v="140", "Not=A?Brand";v="24", "Google Chrome";v="140"' \
# -H 'sec-ch-ua-mobile: ?0' \
# -H 'sec-ch-ua-platform: "Windows"'
rm -rf downloads
mkdir downloads
cd downloads
curl -O  'https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-release/software/9.0.0/20260209000323836/aarch64/Ascend-cann-950-ops_9.0.0_linux-aarch64.run' \
  -H 'Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7' \
  -H 'Accept-Language: zh-CN,zh;q=0.9' \
  -H 'Connection: keep-alive' \
  -b '_frid=6f0aad268d4e4b0dab6f8769f2f78a0a; cbc-sid=2049376437f61e64e0d6ed9eb9622e545bcbf30b9417be15ffff88d4568fe414292023db487637da37aa; vk=e7306a7f-eaaa-4bbf-8949-4a8f7894d4dd; ua=c42bfff30ffd406bb3f88b243e566a19; deviceid=gS1k8sg8; cfThemeFlag=default; XCX9203_XCX9203_cfProjectName=cn-north-4; _fr_ssid=81aec403360344af8763f61a1bd2f7a5; SessionID=6ec8dff3-2639-4481-b2df-97bf73c1ffb7; ad_mdm=; ad_cmp=; ad_ctt=; ad_tm=; user_tag=15bb7e6d67a14011b54616fadf9d8143; domain_tag=c42bfff30ffd406bb3f88b243e566a19; popup_max_time=360; masked_phone=186****4574; masked_user=X***203; masked_domain=X***203; usite=cn; x-framework-ob=; ECO_CN_ID=HvVaSEwD9_fchlfZJan7JQ.._-_1770369097_-_DxO_BMG8zBapGnhQ7JBz1ORYo_0.; csrf-eco=2adadbf3-5cf1-4f9b-8b5f-08308cee13cb; graystatus=inGray; ad_sc=gitcodedspace; ad_adp=gitcodeEnvironment; cf=gitcodedspace; LastAdSource=gitcodedspace; ECO_CN_ID_M3=yy2XOBUuTmWEHEsirFxcqg.._-_1770369098_-_GMUa2fCRFGMeIN7eBEV_M09FskM.; locale=zh-cn' \
  -H 'Referer: https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-release/software/9.0.0/20260209000323836/x86_64/' \
  -H 'Sec-Fetch-Dest: document' \
  -H 'Sec-Fetch-Mode: navigate' \
  -H 'Sec-Fetch-Site: same-origin' \
  -H 'Sec-Fetch-User: ?1' \
  -H 'Upgrade-Insecure-Requests: 1' \
  -H 'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36' \
  -H 'sec-ch-ua: "Not(A:Brand";v="8", "Chromium";v="144", "Google Chrome";v="144"' \
  -H 'sec-ch-ua-mobile: ?0' \
  -H 'sec-ch-ua-platform: "Windows"'

  curl -O  'https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-release/software/9.0.0/20260209000323836/aarch64/Ascend-cann-toolkit_9.0.0_linux-aarch64.run' \
  -H 'Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7' \
  -H 'Accept-Language: zh-CN,zh;q=0.9' \
  -H 'Connection: keep-alive' \
  -b '_frid=6f0aad268d4e4b0dab6f8769f2f78a0a; cbc-sid=2049376437f61e64e0d6ed9eb9622e545bcbf30b9417be15ffff88d4568fe414292023db487637da37aa; vk=e7306a7f-eaaa-4bbf-8949-4a8f7894d4dd; ua=c42bfff30ffd406bb3f88b243e566a19; deviceid=gS1k8sg8; cfThemeFlag=default; XCX9203_XCX9203_cfProjectName=cn-north-4; _fr_ssid=81aec403360344af8763f61a1bd2f7a5; SessionID=6ec8dff3-2639-4481-b2df-97bf73c1ffb7; ad_mdm=; ad_cmp=; ad_ctt=; ad_tm=; user_tag=15bb7e6d67a14011b54616fadf9d8143; domain_tag=c42bfff30ffd406bb3f88b243e566a19; popup_max_time=360; masked_phone=186****4574; masked_user=X***203; masked_domain=X***203; usite=cn; x-framework-ob=; ECO_CN_ID=HvVaSEwD9_fchlfZJan7JQ.._-_1770369097_-_DxO_BMG8zBapGnhQ7JBz1ORYo_0.; csrf-eco=2adadbf3-5cf1-4f9b-8b5f-08308cee13cb; graystatus=inGray; ad_sc=gitcodedspace; ad_adp=gitcodeEnvironment; cf=gitcodedspace; LastAdSource=gitcodedspace; ECO_CN_ID_M3=yy2XOBUuTmWEHEsirFxcqg.._-_1770369098_-_GMUa2fCRFGMeIN7eBEV_M09FskM.; locale=zh-cn' \
  -H 'Referer: https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/cann-run-release/software/9.0.0/20260209000323836/x86_64/' \
  -H 'Sec-Fetch-Dest: document' \
  -H 'Sec-Fetch-Mode: navigate' \
  -H 'Sec-Fetch-Site: same-origin' \
  -H 'Sec-Fetch-User: ?1' \
  -H 'Upgrade-Insecure-Requests: 1' \
  -H 'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36' \
  -H 'sec-ch-ua: "Not(A:Brand";v="8", "Chromium";v="144", "Google Chrome";v="144"' \
  -H 'sec-ch-ua-mobile: ?0' \
  -H 'sec-ch-ua-platform: "Windows"'