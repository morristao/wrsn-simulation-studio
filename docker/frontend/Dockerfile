FROM nginx:stable-alpine
COPY docker/frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY monitor/platform.html /usr/share/nginx/html/index.html
COPY monitor/platform.js monitor/viewer.js monitor/settings.js /usr/share/nginx/html/
COPY LICENSE /usr/share/nginx/html/LICENSE
